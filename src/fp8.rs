//! Dense V4 reference miner. CPU commitment and quantization, CUDA ticket search.
use crate::{
    fp8test,
    protocol::{compact_floor, compact_value, PoolJob},
};
use anyhow::{ensure, Result};
use pearl_blake3::MerkleTree;
use zk_pow::{
    v2::ffi::plain_proof::MatrixMerkleProof,
    v4::api::{
        compute::{bf16_div, bf16_fma, bf16_mul},
        cpu_b::{noise_lines, prepare_rows, BRows, DeviceArithmetic, RANK},
        dtype::f32_to_bf16,
        plain_proof::PlainProofV4,
        prequant::{exact_norms, BLOCK_SIZE},
        primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
        proof_utils::operand_digest_fp10,
        public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
        quantization::{MAX_E4M3, NOISE_TARGET_NORM, NORM_FLOOR},
        verify::verify_plain_proof,
    },
};

const M: usize = 160;
const N: usize = 256;
const K: usize = 1024;
const H: usize = 16;
const W: usize = 32;
const DEVICE: Device = Device::B200;
const HASH: HashId = HashId::Blake3Chunk1024;
pub const MACS: usize = M * N * K;

// Dense transcript, matching zk-pow v4/api/transcript.rs. The upstream
// transcript encoders are crate-private. The verifier derives them independently.
fn labelled(label: &[u8], parts: &[&[u8]]) -> Hash256 {
    let mut h = blake3::Hasher::new_keyed(blake3::hash(label).as_bytes());
    for bytes in parts {
        h.update(bytes);
    }
    *h.finalize().as_bytes()
}

struct Operand {
    values: MerkleTree,
    scales: MerkleTree,
    noised: Vec<u8>,
    seed: Hash256,
}

impl Operand {
    fn build(
        params: &OperandParams,
        key: Hash256,
        b_seed: Option<Hash256>,
        codes: Vec<i8>,
    ) -> Result<Self> {
        let rows = params.num_rows as usize;
        let scales = vec![0x3f80u16; rows * K / BLOCK_SIZE];
        let tree =
            |bytes: Vec<u8>| MerkleTree::with_chunk_len(&HASH.pad(&bytes), key, HASH.chunk_len());
        let values = tree(codes.iter().map(|&x| x as u8).collect())?;
        let scale_tree = tree(scales.iter().flat_map(|x| x.to_le_bytes()).collect())?;
        let digest = operand_digest_fp10(&values.root(), &scale_tree.root(), &key);
        let mut wire = Vec::new();
        if b_seed.is_none() {
            wire.extend((K as u32).to_le_bytes());
            wire.extend((RANK as u16).to_le_bytes());
            wire.extend([Quant::Fp8E4M3Prequant as u8, DEVICE as u8]);
        }
        wire.extend(params.num_rows.to_le_bytes());
        wire.push(HASH as u8);
        wire.extend(params.tile_size.to_le_bytes());
        let seed = match b_seed {
            Some(b) => labelled(b"pearl/v4/FP8/seed-A", &[&digest, &b, &key, &wire]),
            None => labelled(b"pearl/v4/FP8/seed-B", &[&digest, &key, &wire, &[0, 0]]),
        };

        // Both F bases are keyed by seed B. The CPU row routine consumes
        // rank-major F and uses its opposite-side F only for the unused peel.
        let side = u8::from(b_seed.is_none());
        let line_key = |s: &Hash256| blake3::keyed_hash(s, b"pearl/v4/FP8/noise-line");
        let mut e = vec![0; rows * RANK];
        let mut lines = vec![0; K * RANK];
        noise_lines(line_key(&seed).as_bytes(), side, 0, &mut e)?;
        noise_lines(
            line_key(&b_seed.unwrap_or(seed)).as_bytes(),
            side,
            1,
            &mut lines,
        )?;
        let mut f = vec![0; lines.len()];
        for (i, x) in lines.into_iter().enumerate() {
            f[i % RANK * K + i / RANK] = x;
        }

        let delta = DEVICE.delta() * (RANK as f64).sqrt();
        let delta_r = f32_to_bf16(delta as f32)?;
        let ratio = f32_to_bf16((delta / NOISE_TARGET_NORM.powi(2)) as f32)?;
        let floor = f32_to_bf16(NORM_FLOOR)?;
        let (mut alpha, mut beta, mut l2) = (Vec::new(), Vec::new(), Vec::new());
        for (rms, peak) in exact_norms(&codes, &scales, rows, K, BLOCK_SIZE)? {
            let norm = rms.max(floor);
            let a = bf16_div(
                f32_to_bf16(MAX_E4M3)?,
                bf16_fma(delta_r, norm, peak.max(floor))?,
            )?;
            alpha.push(a);
            beta.push(bf16_mul(bf16_mul(a, norm)?, ratio)?);
            l2.push(norm);
        }
        let input = BRows {
            codes: &codes,
            scales: &scales,
            alpha: &alpha,
            beta: &beta,
            l2: &l2,
            e_b: &e,
            f_a: &f,
            f_b: &f,
        };
        let arithmetic = DeviceArithmetic {
            window_bits: (DEVICE.fp8_window_bits() + 1) as u16,
            strip_g: DEVICE.downscale_g(),
        };
        let mut noised = vec![0; rows * K];
        prepare_rows(&input, arithmetic, &mut noised, &mut vec![0; rows * RANK])?;
        Ok(Self {
            values,
            scales: scale_tree,
            noised,
            seed,
        })
    }

    fn open(&self, tile: usize, size: usize, scales: bool) -> MatrixMerkleProof {
        let (tree, width) = if scales {
            (&self.scales, 2 * K / BLOCK_SIZE)
        } else {
            (&self.values, K)
        };
        let start = tile * size;
        let leaves: Vec<_> = (start * width / HASH.chunk_len()
            ..((start + size) * width).div_ceil(HASH.chunk_len()))
            .collect();
        MatrixMerkleProof {
            proof: tree.get_multileaf_proof(&leaves),
            row_indices: (start..start + size).collect(),
        }
    }
}

fn random_codes(rows: usize) -> Result<Vec<i8>> {
    let mut bytes = vec![0; 2 * rows * K];
    getrandom::getrandom(&mut bytes).map_err(|e| anyhow::anyhow!("FP8 randomness: {e}"))?;
    Ok(bytes
        .chunks_exact(2)
        .map(|p| ((p[0] & 127) as i16 + (p[1] & 127) as i16 - 127) as i8)
        .collect())
}

pub struct Job {
    header: IncompleteBlockHeader,
    params: JobParams,
    b: Operand,
    pub bits: u32,
    search: fp8test::Search,
}

impl Job {
    pub fn new(pool: &PoolJob) -> Result<Self> {
        let header = IncompleteBlockHeader::from_bytes(&pool.header)?;
        let parent = pool
            .parent
            .ok_or_else(|| anyhow::anyhow!("missing FP8 parent"))?;
        let params = Self::params(parent);
        params.check_ancestry(&header, &[])?;
        let key = labelled(b"pearl/v4/FP8/key-B", &[&parent.to_bytes()]);
        let b = Operand::build(&params.operands.b, key, None, random_codes(N)?)?;
        let bits = compact_floor(pool.raw_target)?;
        let mut bound = [0; 32];
        compact_value(bits)
            .saturating_mul((H * W * K).into())
            .to_little_endian(&mut bound);
        let search = fp8test::Search::new(&b.noised, &bound)?;
        Ok(Self {
            header,
            b,
            params,
            bits,
            search,
        })
    }

    fn params(parent: BlockHeader) -> JobParams {
        let operand = |rows, size| OperandParams {
            num_rows: rows as u32,
            hash_id: HASH,
            tile_size: size as u32,
        };
        JobParams {
            ancestor_header: parent,
            common: CommonParams {
                k: K as u32,
                r: RANK as u16,
                quant: Quant::Fp8E4M3Prequant,
                device: DEVICE,
            },
            operands: Sides {
                a: operand(M, H),
                b: operand(N, W),
            },
            moe: None,
        }
    }

    pub fn round(&self, mut submit: impl FnMut(u32, Vec<u8>, f64) -> Result<bool>) -> Result<()> {
        let key = labelled(b"pearl/v4/FP8/key-A", &[&self.header.to_bytes()]);
        let a = Operand::build(
            &self.params.operands.a,
            key,
            Some(self.b.seed),
            random_codes(M)?,
        )?;
        let jackpot = blake3::keyed_hash(&a.seed, b"pearl/v4/FP8/jackpot");
        let hits = self.search.hits(&a.noised, jackpot.as_bytes())?;
        for hit in hits {
            let (i, j) = ((hit >> 16) as usize, (hit & 65535) as usize);
            ensure!(i < M / H && j < N / W, "invalid FP8 tile");
            let open = |scales| Sides {
                a: a.open(i, H, scales),
                b: self.b.open(j, W, scales),
            };
            let proof = PlainProofV4 {
                job: self.params.clone(),
                ancestor_chain: vec![],
                values: open(false),
                scales: open(true),
                moe_witness: None,
            };
            let start = std::time::Instant::now();
            if let Err(e) = verify_plain_proof(&self.header, &proof, Some(self.bits)) {
                if e.to_string() == "The jackpot is not admissible" {
                    continue;
                }
                return Err(e);
            }
            if !submit(
                hit,
                proof.to_bytes()?,
                start.elapsed().as_secs_f64() * 1000.0,
            )? {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_operands_match_upstream_and_proof_round_trips() -> Result<()> {
        let parent = BlockHeader::default();
        let header = IncompleteBlockHeader {
            prev_block: parent.block_hash(),
            merkle_root: [7; 32],
            nbits: 0x2100ffff,
            ..Default::default()
        };
        let params = Job::params(parent);
        // Recreate the deterministic triangular int8 input of testdata/fp8.
        let mut state = 0x1234_5678_9abc_def1u64 ^ K as u64;
        let mut codes = |rows: usize| -> Vec<i8> {
            (0..rows * K)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state & 127) as i16 + ((state >> 16) & 127) as i16 - 127) as i8
                })
                .collect()
        };
        let a_codes = codes(M);
        let b = Operand::build(
            &params.operands.b,
            labelled(b"pearl/v4/FP8/key-B", &[&parent.to_bytes()]),
            None,
            codes(N),
        )?;
        let a = Operand::build(
            &params.operands.a,
            labelled(b"pearl/v4/FP8/key-A", &[&header.to_bytes()]),
            Some(b.seed),
            a_codes,
        )?;
        assert!(a.noised == include_bytes!("../testdata/fp8/a.bin").as_slice());
        assert!(b.noised == include_bytes!("../testdata/fp8/b.e4m3.bin").as_slice());
        assert_eq!(
            blake3::keyed_hash(&a.seed, b"pearl/v4/FP8/jackpot").as_bytes(),
            include_bytes!("../testdata/fp8/jkey.bin")
        );
        let open = |scales| Sides {
            a: a.open(0, H, scales),
            b: b.open(0, W, scales),
        };
        let proof = PlainProofV4 {
            job: params,
            ancestor_chain: vec![],
            values: open(false),
            scales: open(true),
            moe_witness: None,
        };
        let decoded = PlainProofV4::from_bytes(&proof.to_bytes()?)?;
        verify_plain_proof(&header, &decoded, None)?;
        assert!(verify_plain_proof(&header, &decoded, Some(0x1d00ffff)).is_err());
        Ok(())
    }
}
