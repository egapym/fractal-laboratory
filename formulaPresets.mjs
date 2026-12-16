import { splitTopLevelArgs } from './customFunctionParser.mjs'

// プリセットの計算は式として評価する。ここでは表示する式と級数の定数を組み立てる。
const def = (name, parameter, value, result) => `def(${name},${parameter},${value},\n${result})`
const scope = (bindings, body) => `let(${bindings}, ${body})`

// NIST DLMF 10.2, 10.17。級数と Hankel の漸近展開。
export function bessel(name, order, result) {
  const parity = order === 0 ? '' : 'iflt(Re(x),0,-1,1)*'
  const seed = order === 0 ? '' : 'x/2*'
  const series = `${seed}series(k,-x*x/4,22,1/(k*(k+${order})))`
  const asymptotic = def(
    'a',
    'j',
    `(${4 * order * order}-(2*j-1)^2)/(8*j)`,
    scope(
      `w,iflt(Re(x),0,-x,x), r,1/w, t,w-pi*${order / 2 + 0.25}, q,-r*r`,
      `${parity}sqrt(2*r/pi)*(cos(t)*series(k,q,8,a(2*k-1)*a(2*k)) - sin(t)*a(1)*r*series(k,q,7,a(2*k)*a(2*k+1)))`,
    ),
  )
  return def(name, 'x', `iflt(abs2(x),64,${series},${asymptotic})`, result)
}

const besselJ0 = bessel('j', 0, 'j(z)')
const besselJ1 = bessel('j', 1, 'j(z)')

// Weideman (1994, DOI: 10.1137/0731077) の32項有理近似。係数は定数として展開する。
const erfScale = 4.756828460010884
const erfCoefficients = [
  '2.572253408124569,2.263537299900268,1.825669629632481,1.345544169234545,',
  '0.9019254893648,0.5460139720639342,0.2954445107150873,0.1406071622689378,',
  '0.05730440352983719,0.01900615578484548,0.004519541105349286,0.0003925913607007896,',
  '-0.0002453298027001812,-0.0001307544925460985,-2.140961920181826e-5,6.821031944000645e-6,',
  '4.401531731530374e-6,4.255833137355632e-7,-4.184076371185529e-7,-1.481307891793793e-7,',
  '2.293043903089131e-8,2.379755670492633e-8,8.12488917405019e-10,-3.208015220602109e-9,',
  '-5.231022115795881e-10,4.153742283768118e-10,1.165823850551327e-10,-5.544247434751948e-11,',
  '-2.154362353454026e-11,8.030394123342998e-12,3.741034357970915e-12,-1.303348124509093e-12',
].join('')
const erf = (result) =>
  def(
    'f',
    'x',
    scope(
      'q,-x*x',
      'iflt(abs2(x),4,2*x/sqrt(pi)*series(k,q,26,(2*k-1)/(k*(2*k+1))),' +
        scope(
          `s,iflt(Re(x),0,-1,1), w,s*x, r,1/(${erfScale}+w), u,(${erfScale}-w)*r,` +
            `y,1-exp(q)*r*(1/sqrt(pi)+2*r*poly(u,${erfCoefficients}))`,
          'iflt(|Re(x)|,1e-20,i*Im(y),s*y)',
        ) +
        ')',
    ),
    result,
  )
const errorFunction = erf('f(z)')

const lambertSeed = 'iflt(abs2(p),3,s,iflt(abs2(z-1),0.5625,ln(1+z),iflt(abs2(z),0.64,ln(1+z),let(l,ln(z),l-ln(l)))))'
const lambertStep = scope('d,w-z*exp(-w), v,w+1', 'w-2*v*d/(2*v*v-(v+1)*d)')
const lambertW = scope(
  'p,sqrt(2*(1+e*z)), s,poly(p,-1,1,-1/3,11/72)',
  `iflt(abs2(p),0.0144,poly(p,-1,1,-1/3,11/72,-43/540,769/17280,-221/8505),iterateUntil(k,w,20,${lambertSeed},1e-7,${lambertStep}))`,
)

const dilog = scope(
  [
    'inv,iflt(1,abs2(z),1,0), g,iflt(inv,0.5,z,1/z), r,iflt(0.5,Re(g),1,0),',
    'w,iflt(r,0.5,g,1-g), t,-ln(1-w),',
    'y,t-t*t/4+t^3*poly(t*t,1/36,-1/3600,1/211680,-1/10886400,1/526901760,',
    '-691/16999766784000,1/1120863744000,-3617/181400588328960000),',
    's,iflt(r,0.5,y,pi^2/6-y-iflt(abs2(w),1e-20,0,ln(w)*ln(1-w)))',
  ].join(''),
  'iflt(inv,0.5,s,-pi^2/6-ln(-z)^2/2-s)',
)

const positivePsi = (result) =>
  def(
    'psi',
    'x',
    scope(
      'm,8-Re(x), l,iflt(m,0,0,m-fract(m)+1), t,x+l, q,1/t^2',
      [
        'ln(t)-1/(2*t)-sum(k,0,l-1,1/(x+k))',
        '-q*poly(q,1/12,-1/120,1/252,-1/240,1/132,-691/32760,1/12,-3617/8160)',
      ].join(''),
    ),
    result,
  )
const digammaFormula = (result) =>
  positivePsi(
    def(
      'f',
      'x',
      [
        'iflt(Re(x),0.5,',
        scope(
          [
            'y,Re(x)+0.5,t,pi*(Re(x)-y+fract(y)),h,2*pi*|Im(x)|,a,exp(-h),',
            'd,iflt(h,0.01,h*poly(h,1,-0.5,1/6,-1/24),1-a),v,d*d+4*a*sin(t)^2',
          ].join(''),
          'iflt(v,1e-30,1e20,psi(1-x)-pi*(2*a*sin(2*t)-i*iflt(Im(x),0,-1,1)*d*(1+a))/v)',
        ),
        ',psi(x))',
      ].join(''),
      result,
    ),
  )
const digamma = digammaFormula('f(z)')

// NIST DLMF 9.4, 9.7。扇形を変えるときは接続公式を使う。
function airy(derivative, result) {
  const series = (offset) => `series(k,q,18,1/(k*(k${offset})))`
  const core = derivative
    ? `0.3550280538878172*x^2/2*${series('+2/3')}-0.2588194037928068*(${series('+1/3')}+x^3/4*${series('+4/3')})`
    : `0.3550280538878172*${series('-1/3')}-0.2588194037928068*x*${series('+1/3')}`
  const coefficients = [1]
  let term = 1
  for (let k = 1; k <= 12; k++) {
    term *= -((6 * k - 5) * (6 * k - 1)) / (72 * k)
    coefficients.push(derivative ? (-term * (6 * k + 1)) / (6 * k - 1) : term)
  }
  const connect = derivative ? 'conj(o)*a(o*x)+o*a(conj(o)*x)' : 'o*a(o*x)+conj(o)*a(conj(o)*x)'
  const asymptotic = scope(
    'h,sqrt(sqrt(v)), t,2*h*h*v/3',
    `${derivative ? '-h' : '1/h'}*exp(-t)*poly(1/t,${coefficients.map((v) => Number(v.toPrecision(9))).join(',')})/(2*sqrt(pi))`,
  )
  const value = scope(
    'd,|x|,r,iflt(0.8*d,Re(x),4.25,5)',
    `iflt(d,r,${scope('q,x^3/9', core)},iflt(Re(x),-d/2,${scope('o,(-1+i*sqrt(3))/2', `-(${connect})`)},a(x)))`,
  )
  return def('a', 'v', asymptotic, def('f', 'x', value, result))
}
const airyAi = airy(false, 'f(z)')
const airyAiPrime = airy(true, 'f(z)')

const stirling = (result) =>
  def(
    'lg',
    'x',
    scope(
      't,x+8, q,1/t^2',
      [
        '(t-0.5)*ln(t)-t+ln(2*pi)/2+poly(q,1/12,-1/360,1/1260,-1/1680,1/1188,-691/360360)/t',
        '-sum(k,0,7,ln(x+k))',
      ].join(''),
    ),
    result,
  )
const phase = (result) =>
  def(
    'dir',
    'x',
    scope('q,x+0.5,k,q-fract(q)', 'i^k*rotate(1,pi*(x-k)/2)'),
    def('dif', 'x', 'iflt(x,0.01,x*poly(x,1,-0.5,1/6,-1/24),1-exp(-x))', result),
  )
const bernoulli = [
  1 / 12,
  -1 / 720,
  1 / 30240,
  -1 / 1209600,
  1 / 47900160,
  -691 / 1307674368000,
  1 / 74724249600,
  -3617 / 10670622842880000,
]
const ratios = bernoulli.slice(1).map((value, i) => Number((value / bernoulli[i]).toPrecision(14)))
const bernoulliRatio = ratios.reduceRight(
  (rest, value, i) => (i === ratios.length - 1 ? String(value) : `iflt(j,${i + 2},${value},${rest})`),
  '',
)
const zetaTermCount = 'let(h,0.6*|Im(s)|,m,iflt(Re(s),0,4,8),iflt(h,m,m,iflt(h,192,h-fract(h)+1,192)))'

// NIST DLMF 25.11。補正項の連続積と導関数を同じ漸化式で進める。
function eulerMaclaurin(name, parameter, derivative, result) {
  const finiteSum = derivative ? '-sum(k,0,num-1,let(l,ln(a+k),l*exp(-s*l)))' : 'sum(k,0,num-1,exp(-s*ln(a+k)))'
  const tail = derivative ? '-l*power/2-tail*(l+1/p)' : '+power/2+tail'
  const ratio = 'let(r,s+2*k,b(k)*(r-1)*r)'
  const correction = derivative ? `seriesSlope(k,7,s,1-s*l,${ratio}*q,b(k)*(2*s+4*k-1)*q)` : `s*series(k,q,7,${ratio})`
  const approximation = scope('tail,t*power/p', `${finiteSum}${tail}+power*(${correction})/(12*t)`)
  return def(
    name,
    's',
    scope(
      `a,${parameter},num,${zetaTermCount},t,a+num,l,ln(t),q,1/(t*t),p,s-1,power,exp(-s*l)`,
      `iflt(abs2(p),1e-16,1e20,${approximation})`,
    ),
    result,
  )
}
function zetaDerivative(result) {
  const reflected = scope(
    [
      'x,1-s,h,pi*|Im(s)|,d,dir(Re(s)),ev,1-dif(h)/2,od,iflt(Im(s),0,-1,1)*dif(h)/2,',
      'sc,Re(d)*ev-i*Im(d)*od,ss,Im(d)*ev+i*Re(d)*od,y,v(x)',
    ].join(''),
    'exp(lg(x)+s*ln(2*pi)+h/2-ln(pi))*(pi*sc*y/2+ss*((ln(2*pi)-psi(x))*y-g(x)))',
  )
  return stirling(
    phase(
      positivePsi(
        def(
          'b',
          'j',
          bernoulliRatio,
          eulerMaclaurin(
            'v',
            1,
            false,
            eulerMaclaurin('g', 1, true, def('f', 's', `iflt(Re(s),-0.75,${reflected},g(s))`, result)),
          ),
        ),
      ),
    ),
  )
}
const zetaPrime = zetaDerivative('f(z)')

// ζ の傾きを中心差分で近似し、残差は converge で再利用する。
export const zetaNewton = def(
  'slope',
  's',
  '(zeta(s+0.002)-zeta(s-0.002))/0.004',
  'converge(z+c,res,zeta(z),z-res/slope(z),2e-5)',
)

function hurwitz(parameter, result) {
  const term = 'let(w,dir(4*fract(k*a)+Re(s)),(Im(w)*(1-d/2)+i*Re(w)*sg*d/2)*exp((s-1)*ln(k)))'
  const reflected = scope(
    `a,${parameter},h,pi*|Im(s)|,d,dif(h),sg,iflt(Im(s),0,-1,1)`,
    `exp(lg(1-s)+(s-1)*ln(2*pi)+ln(2)+h/2)*sum(k,1,96,${term})`,
  )
  return stirling(
    phase(
      def(
        'b',
        'j',
        bernoulliRatio,
        eulerMaclaurin('g', parameter, false, def('f', 's', `iflt(Re(s),-2.5,${reflected},g(s))`, result)),
      ),
    ),
  )
}
const hurwitzZeta = hurwitz(0.75, 'f(z)')

// テータ級数を u=2*cos(2*v) の実係数多項式にまとめる。係数も式に展開する。
function thetaPolynomials(m) {
  const agm = (b) => {
    let a = 1
    for (let k = 0; k < 8; k++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)]
    return a
  }
  const rate = agm(Math.sqrt(1 - m))
  const otherRate = agm(Math.sqrt(m))
  const nome = Math.exp((-Math.PI * rate) / otherRate)
  const polys = [[], [], [], []]
  const weights = [
    (k) => (-1) ** k * nome ** (k * (k + 1)),
    (k) => nome ** (k * (k + 1)),
    (k) => nome ** (k * k),
    (k) => (-1) ** k * nome ** (k * k),
  ]
  const seeds = [
    [1, 1],
    [-1, 1],
    [0, 1],
    [0, 1],
  ]
  for (let kind = 0; kind < 4; kind++) {
    let previous = kind < 2 ? [1] : [2]
    let current = seeds[kind]
    polys[kind][0] = 1
    for (let k = 1; k <= 4; k++) {
      const weight = weights[kind](k)
      current.forEach((coefficient, j) => {
        polys[kind][j] = (polys[kind][j] ?? 0) + coefficient * weight
      })
      const next = [0, ...current]
      previous.forEach((value, j) => {
        next[j] -= value
      })
      previous = current
      current = next
    }
  }
  const constants = polys.map((coefficients) =>
    coefficients.reduceRight((total, coefficient) => 2 * total + coefficient, 0),
  )
  const format = (value) => Number(value.toPrecision(14))
  return {
    rate: format(rate),
    otherRate: format(otherRate),
    constants: constants.map(format),
    polys: polys.map((coefficients) => `poly(u,${coefficients.map(format).join(',')})`),
  }
}
function jacobi(kind, m, result) {
  const {
    rate,
    otherRate,
    constants: [, b, c, d],
    polys: [p, q, r, s],
  } = thetaPolynomials(m)
  const value = [
    `(-1)^Re(k)*${c / b}*sin(v)*${p}/den`,
    `(-1)^(Re(k)+Im(k))*${d / b}*cos(v)*${q}/den`,
    `(-1)^Im(k)*${d / c}*${r}/den`,
  ][kind]
  return def(
    'f',
    'x',
    scope(
      [
        `g,${rate},h,${otherRate},t,(g*Re(x)+i*h*Im(x))/(2*pi)+(1+i)/2,`,
        `k,t-fract(t),v,g*x-pi*(Re(k)+i*g/h*Im(k)),u,2*cos(2*v),den,${s}`,
      ].join(''),
      value,
    ),
    result,
  )
}
const jacobiSn = jacobi(0, 0.5, 'f(z)')
const jacobiCn = jacobi(1, 0.5, 'f(z)')
const jacobiDn = jacobi(2, 0.5, 'f(z)')

const square = thetaPolynomials(0.5)
const weierstrass = (result) =>
  def(
    'f',
    'x',
    scope(
      'w,x+(1+i)/2,p,x-(w-fract(w)),q,p*p,d,abs2(p)',
      `iflt(d,1e-16,1e20,iflt(d,0.0009,1/q+9.45363600450*q,${scope(
        `v,pi*p,u,2*cos(2*v),r,${square.constants[1] / square.constants[2]}*${square.polys[3]}/(sin(v)*${square.polys[0]})`,
        '3.708149354602744^2*(r*r-0.5)',
      )}))`,
    ),
    result,
  )
const weierstrassP = weierstrass('f(z)')

export const approximationExpressions = {
  besselJ0,
  besselJ1,
  zetaPrime,
  errorFunction,
  lambertW,
  weierstrassP,
  dilog,
  digamma,
  airyAi,
  airyAiPrime,
  hurwitzZeta,
  jacobiSn,
  jacobiCn,
  jacobiDn,
}

export function formatProgram(expression) {
  const lines = []
  while (expression.startsWith('def(')) {
    const [name, parameter, value, result] = splitTopLevelArgs(expression.slice(4, -1))
    lines.push(`${name}(${parameter}) = ${value};`)
    expression = result
  }
  return [...lines, expression].join('\n')
}
