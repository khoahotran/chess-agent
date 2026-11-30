//! MLP value net 772 -> H1 -> H2 -> 1 (ReLU, ReLU, tanh). Output = expected result for the side to move.
//! File format `weights.bin` (little endian): b"CHNN", u32 n_in, u32 h1, u32 h2, then f32 arrays
//! w1[n_in][h1], b1[h1], w2[h1][h2], b2[h2], w3[h2], b3[1] (row-major, input-major, like numpy W.T).
use std::io::{self, Read, Write};

#[derive(Clone)]
pub struct Net {
    pub n_in: usize,
    pub h1: usize,
    pub h2: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
}

impl Net {
    pub fn zeros(n_in: usize, h1: usize, h2: usize) -> Net {
        let z = |n: usize| vec![0.0; n];
        Net { n_in, h1, h2, w1: z(n_in * h1), b1: z(h1), w2: z(h1 * h2), b2: z(h2), w3: z(h2), b3: z(1) }
    }

    pub fn arrays(&self) -> [&Vec<f32>; 6] {
        [&self.w1, &self.b1, &self.w2, &self.b2, &self.w3, &self.b3]
    }

    pub fn arrays_mut(&mut self) -> [&mut Vec<f32>; 6] {
        [&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2, &mut self.w3, &mut self.b3]
    }

    pub fn load(path: &str) -> io::Result<Net> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        if bytes.len() < 16 || &bytes[..4] != b"CHNN" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a CHNN weights file"));
        }
        let u = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let (n_in, h1, h2) = (u(4), u(8), u(12));
        let floats: Vec<f32> = bytes[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let sizes = [n_in * h1, h1, h1 * h2, h2, h2, 1];
        if floats.len() != sizes.iter().sum::<usize>() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "weights size does not match header"));
        }
        let mut it = floats.into_iter();
        let mut take = |n: usize| it.by_ref().take(n).collect::<Vec<f32>>();
        Ok(Net { n_in, h1, h2, w1: take(sizes[0]), b1: take(sizes[1]), w2: take(sizes[2]),
                 b2: take(sizes[3]), w3: take(sizes[4]), b3: take(sizes[5]) })
    }

    pub fn save(&self, path: &str) -> io::Result<()> {
        let mut f = io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"CHNN")?;
        for n in [self.n_in, self.h1, self.h2] {
            f.write_all(&(n as u32).to_le_bytes())?;
        }
        for arr in self.arrays() {
            for x in arr.iter() {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        f.flush()
    }

    /// Forward pass on sparse active feature indices.
    pub fn eval(&self, active: &[usize]) -> f32 {
        let mut a = self.b1.clone();
        for &i in active {
            let row = &self.w1[i * self.h1..(i + 1) * self.h1];
            for (x, w) in a.iter_mut().zip(row) {
                *x += w;
            }
        }
        let mut h = self.b2.clone();
        for (j, &x) in a.iter().enumerate() {
            if x > 0.0 {
                let row = &self.w2[j * self.h2..(j + 1) * self.h2];
                for (y, w) in h.iter_mut().zip(row) {
                    *y += x * w;
                }
            }
        }
        let out: f32 = self.b3[0] + h.iter().zip(&self.w3).map(|(&y, w)| y.max(0.0) * w).sum::<f32>();
        out.tanh()
    }

    /// Same forward pass as `eval`, then adds d(scale * (out - target)^2)/d(params) into `g`.
    /// Layer 1 gradient is written only to the active rows. Returns `out`.
    pub fn backprop(&self, active: &[u16], target: f32, scale: f32, g: &mut Net) -> f32 {
        let (h1, h2) = (self.h1, self.h2);
        let mut a = self.b1.clone();
        for &i in active {
            for (x, w) in a.iter_mut().zip(&self.w1[i as usize * h1..(i as usize + 1) * h1]) {
                *x += w;
            }
        }
        let mut z = self.b2.clone();
        for (j, &x) in a.iter().enumerate() {
            if x > 0.0 {
                for (y, w) in z.iter_mut().zip(&self.w2[j * h2..(j + 1) * h2]) {
                    *y += x * w;
                }
            }
        }
        let out = (self.b3[0] + z.iter().zip(&self.w3).map(|(&y, w)| y.max(0.0) * w).sum::<f32>()).tanh();
        let d3 = scale * 2.0 * (out - target) * (1.0 - out * out);
        g.b3[0] += d3;
        let mut d2 = vec![0.0; h2];
        for k in 0..h2 {
            if z[k] > 0.0 {
                g.w3[k] += d3 * z[k];
                d2[k] = d3 * self.w3[k];
                g.b2[k] += d2[k];
            }
        }
        let mut d1 = vec![0.0; h1];
        for j in 0..h1 {
            if a[j] > 0.0 {
                let (gw, w) = (&mut g.w2[j * h2..(j + 1) * h2], &self.w2[j * h2..(j + 1) * h2]);
                for k in 0..h2 {
                    gw[k] += a[j] * d2[k];
                    d1[j] += w[k] * d2[k];
                }
                g.b1[j] += d1[j];
            }
        }
        for &i in active {
            for (gw, d) in g.w1[i as usize * h1..(i as usize + 1) * h1].iter_mut().zip(&d1) {
                *gw += d;
            }
        }
        out
    }
}
