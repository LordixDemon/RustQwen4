use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq4Nl = 20,
    Iq4Xs = 23,
    Bf16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            20 => Ok(Self::Iq4Nl),
            23 => Ok(Self::Iq4Xs),
            30 => Ok(Self::Bf16),
            _ => bail!("unsupported GGML type id {}", v),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::Iq4Nl => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K | Self::Iq4Xs => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Iq4Xs => 136,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    pub fn nbytes(self, n_elems: usize) -> usize {
        let bs = self.block_size();
        assert!(n_elems % bs == 0, "n_elems {} not divisible by block_size {}", n_elems, bs);
        (n_elems / bs) * self.type_size()
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    Other,
    U32(u32),
    I32(i32),
    F32(f32),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayBool(Vec<bool>),
    ArrayString(Vec<String>),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::ArrayU64(v) => Some(v.clone()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::ArrayI32(v) => Some(v.clone()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as i32).collect()),
            _ => None,
        }
    }

    pub fn as_bool_vec(&self) -> Option<Vec<bool>> {
        match self {
            Self::ArrayBool(v) => Some(v.clone()),
            _ => None,
        }
    }

    pub fn as_str_vec(&self) -> Option<&[String]> {
        match self {
            Self::ArrayString(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub shard_idx: usize,
    pub data_offset: usize,
    pub nbytes: usize,
}

pub struct GgufModelFiles {
    pub shards: Vec<Mmap>,
    pub shard_paths: Vec<PathBuf>,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0 } }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("GGUF EOF at {} + {} > {}", self.pos, n, self.buf.len());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn read_i8(&mut self) -> Result<i8> { Ok(self.read_bytes(1)?[0] as i8) }
    fn read_u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn read_i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn read_u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<MetadataValue> {
        match vtype {
            0 => { let _ = self.read_u8()?; Ok(MetadataValue::Other) }
            1 => { let _ = self.read_i8()?; Ok(MetadataValue::Other) }
            2 => { let _ = self.read_u16()?; Ok(MetadataValue::Other) }
            3 => { let _ = self.read_i16()?; Ok(MetadataValue::Other) }
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => { let _ = self.read_u8()?; Ok(MetadataValue::Other) }
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                let etype = self.read_u32()?;
                let n = self.read_u64()? as usize;
                match etype {
                    4 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u32()?); }
                        Ok(MetadataValue::ArrayU32(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_i32()?); }
                        Ok(MetadataValue::ArrayI32(v))
                    }
                    6 => {
                        for _ in 0..n { let _ = self.read_f32()?; }
                        Ok(MetadataValue::Other)
                    }
                    7 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u8()? != 0); }
                        Ok(MetadataValue::ArrayBool(v))
                    }
                    8 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_string()?); }
                        Ok(MetadataValue::ArrayString(v))
                    }
                    10 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u64()?); }
                        Ok(MetadataValue::ArrayU64(v))
                    }
                    other => {
                        for _ in 0..n { let _ = self.read_value(other)?; }
                        Ok(MetadataValue::ArrayU32(Vec::new()))
                    }
                }
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            _ => bail!("unknown GGUF metadata type {}", vtype),
        }
    }
}

pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("reading dir {}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .gguf files found in {}", path.display());
        }
        return Ok(files);
    }

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid filename {}", path.display()))?;

    if let Some(pos) = name.find("-00001-of-") {
        let prefix = &name[..pos];
        let rest = &name[pos + 10..];
        if let Some(dot) = rest.find(".gguf") {
            if let Ok(total) = rest[..dot].parse::<usize>() {
                let parent = path.parent().unwrap_or_else(|| Path::new("."));
                let mut shards = Vec::with_capacity(total);
                for idx in 1..=total {
                    let shard_name = format!("{}-{:05}-of-{:05}.gguf", prefix, idx, total);
                    let sp = parent.join(shard_name);
                    if !sp.exists() {
                        bail!("missing GGUF shard {}", sp.display());
                    }
                    shards.push(sp);
                }
                return Ok(shards);
            }
        }
    }

    Ok(vec![path.to_path_buf()])
}

impl GgufModelFiles {
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = discover_gguf_shards(path)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();

        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let file = File::open(sp).with_context(|| format!("open {}", sp.display()))?;
            let mmap = unsafe { Mmap::map(&file).with_context(|| format!("mmap {}", sp.display()))? };

            let mut cur = Cursor::new(&mmap);
            let magic = cur.read_bytes(4)?;
            if magic != b"GGUF" {
                bail!("{} is not a GGUF file", sp.display());
            }
            let version = cur.read_u32()?;
            if version < 2 || version > 3 {
                bail!("unsupported GGUF version {} in {}", version, sp.display());
            }
            let n_tensors = cur.read_u64()? as usize;
            let n_kv = cur.read_u64()? as usize;

            let mut alignment: usize = 32;
            for _ in 0..n_kv {
                let k = cur.read_string()?;
                let vtype = cur.read_u32()?;
                let v = cur.read_value(vtype)?;
                if k == "general.alignment" {
                    if let Some(a) = v.as_u32() {
                        alignment = a as usize;
                    }
                }
                if shard_idx == 0 {
                    metadata.insert(k, v);
                } else {
                    metadata.entry(k).or_insert(v);
                }
            }

            let mut raw_tensors = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = cur.read_string()?;
                let n_dims = cur.read_u32()? as usize;
                let mut dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    dims.push(cur.read_u64()? as usize);
                }
                let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
                let rel_offset = cur.read_u64()? as usize;
                raw_tensors.push((name, dims, ggml_type, rel_offset));
            }

            let data_start = (cur.pos + alignment - 1) & !(alignment - 1);
            for (name, dims, ggml_type, rel_offset) in raw_tensors {
                let n_elems: usize = dims.iter().product();
                let nbytes = ggml_type.nbytes(n_elems);
                let abs_offset = data_start + rel_offset;
                if abs_offset + nbytes > mmap.len() {
                    bail!(
                        "tensor {} out of bounds in {}: {} + {} > {}",
                        name, sp.display(), abs_offset, nbytes, mmap.len()
                    );
                }
                tensors.insert(
                    name.clone(),
                    TensorInfo {
                        dims,
                        ggml_type,
                        shard_idx,
                        data_offset: abs_offset,
                        nbytes,
                    },
                );
            }
            shards.push(mmap);
        }

        Ok(Self {
            shards,
            shard_paths,
            metadata,
            tensors,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{}'", name))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        Ok(&self.shards[info.shard_idx][info.data_offset..info.data_offset + info.nbytes])
    }

    pub fn tensor_bytes_by_info(&self, info: &TensorInfo) -> &[u8] {
        &self.shards[info.shard_idx][info.data_offset..info.data_offset + info.nbytes]
    }
}
