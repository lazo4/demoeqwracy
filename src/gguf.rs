use std::{
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

use byteorder::{LittleEndian, ReadBytesExt};

fn read_gguf_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = r.read_u64::<LittleEndian>()? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_gguf_bool<R: Read>(r: &mut R) -> io::Result<bool> {
    match r.read_u8()? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GGUF bool byte: {other:#04x} (expected 0 or 1)"),
        )),
    }
}

#[derive(Debug)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    fn read_from<R: Read>(r: &mut R, val_type: u32) -> io::Result<GgufMetadataValue> {
        match val_type {
            0 => Ok(Self::Uint8(r.read_u8()?)),
            1 => Ok(Self::Int8(r.read_i8()?)),
            2 => Ok(Self::Uint16(r.read_u16::<LittleEndian>()?)),
            3 => Ok(Self::Int16(r.read_i16::<LittleEndian>()?)),
            4 => Ok(Self::Uint32(r.read_u32::<LittleEndian>()?)),
            5 => Ok(Self::Int32(r.read_i32::<LittleEndian>()?)),
            6 => Ok(Self::Float32(r.read_f32::<LittleEndian>()?)),
            7 => Ok(Self::Bool(read_gguf_bool(r)?)),
            8 => Ok(Self::String(read_gguf_string(r)?)),
            9 => {
                let elem_type = r.read_u32::<LittleEndian>()?;
                let len = r.read_u64::<LittleEndian>()? as usize;

                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(Self::read_from(r, elem_type)?);
                }

                Ok(Self::Array(items))
            }
            10 => Ok(Self::Uint64(r.read_u64::<LittleEndian>()?)),
            11 => Ok(Self::Int64(r.read_i64::<LittleEndian>()?)),
            12 => Ok(Self::Float64(r.read_f64::<LittleEndian>()?)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid Uint8 value",
            )),
        }
    }
}

pub fn parse_gguf(file: &Path) -> io::Result<()> {
    let file = File::open(file)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0; 4];
    reader.read_exact(&mut magic)?;

    if &magic != b"GGUF" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Not a GGUF file",
        ));
    }

    let version = reader.read_u32::<LittleEndian>()?;
    let tensor_count = reader.read_u64::<LittleEndian>()?;
    let kv_count = reader.read_u64::<LittleEndian>()?;

    if version != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid GGUF version",
        ));
    }

    for _ in 0..kv_count {
        let key = read_gguf_string(&mut reader)?;
        let val_type = reader.read_u32::<LittleEndian>()?;
        let val = GgufMetadataValue::read_from(&mut reader, val_type)?;

        println!("Key: {}", key);
        println!("Type: {}", val_type);
        println!("Value: {:?}", val);
    }

    Ok(())
}
