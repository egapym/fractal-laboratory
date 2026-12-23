export const FIXED48_WGSL = /* wgsl */ `
// 48 ビットの小数部を持つ符号付き固定小数点。下位・上位の順に格納する。
fn add(a: vec2u, b: vec2u) -> vec2u {
  let low = a.x + b.x;
  return vec2u(low, a.y + b.y + u32(low < a.x));
}

fn neg(a: vec2u) -> vec2u {
  return vec2u(0u - a.x, ~a.y + u32(a.x == 0u));
}

fn negative(a: vec2u) -> bool {
  return (a.y & 0x80000000u) != 0u;
}

fn magnitude(a: vec2u) -> vec2u {
  return select(a, neg(a), negative(a));
}

// 16 ビットずつに分けた部分積を桁ごとに加算する。
fn column(products: vec4u, carry: u32) -> vec2u {
  let low = products & vec4u(65535u);
  let high = products >> vec4u(16u);
  let sum = low.x + low.y + low.z + low.w + carry;
  return vec2u(sum & 65535u, high.x + high.y + high.z + high.w + (sum >> 16u));
}

fn mul(a: vec2u, b: vec2u) -> vec2u {
  let x = magnitude(a);
  let y = magnitude(b);
  let p = vec4u(x.x & 65535u, x.x >> 16u, x.y & 65535u, x.y >> 16u);
  let q = vec4u(y.x & 65535u, y.x >> 16u, y.y & 65535u, y.y >> 16u);
  let c0 = column(vec4u(p.x * q.x, 0u, 0u, 0u), 0u);
  let c1 = column(vec4u(p.x * q.y, p.y * q.x, 0u, 0u), c0.y);
  let c2 = column(vec4u(p.x * q.z, p.y * q.y, p.z * q.x, 0u), c1.y);
  let c3 = column(p * q.wzyx, c2.y);
  let c4 = column(vec4u(0u, p.y * q.w, p.z * q.z, p.w * q.y), c3.y);
  let c5 = column(vec4u(0u, 0u, p.z * q.w, p.w * q.z), c4.y);
  let c6 = p.w * q.w + c5.y;
  // 乗算結果を元のスケールに戻し、最も近い値に丸める。
  let rounded = add(vec2u(c3.x | (c4.x << 16u), c5.x | (c6 << 16u)), vec2u(u32(c2.x >= 32768u), 0u));
  return select(rounded, neg(rounded), negative(a) != negative(b));
}

`
