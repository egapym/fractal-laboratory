/**
 * @author Bert Baron
 * @modified
 */

const jumpTo = [
  {
    label: 'location-1',
    settings: {
      center: [
        { bigInt: '566201638774257818664960', scale: 80 },
        { bigInt: '-419797173471577237225472', scale: 80 },
      ],
      zoom: { bigInt: '785801782749508963559014400000000000000000', scale: 80 },
      max_iter: 1200,
      smooth: true,
      fractalType: 'mandelbrot',
      fractalLabel: 'Mandelbrot: z*z + c',
      fractalDataPresetIndex: 'preset:0',
      iterationFunction: 'z*z + c',
      z0: [0, 0],
      palette: { id: 'lava', density: '1', rotate: '-4' },
    },
  },
  {
    label: 'location-2',
    settings: {
      center: [
        { bigInt: '-32663022892607793277', scale: 64 },
        { bigInt: '-301283389788527614', scale: 64 },
      ],
      zoom: { bigInt: '114369813256999220019200000000000', scale: 64 },
      max_iter: 3400,
      smooth: true,
      fractalType: 'mandelbrot',
      fractalLabel: 'Mandelbrot: z*z + c',
      fractalDataPresetIndex: 'preset:0',
      iterationFunction: 'z*z + c',
      z0: [0, 0],
      palette: { id: 'original', density: '-22', rotate: '-180' },
    },
  },
  {
    label: 'location-3',
    settings: {
      center: [
        { bigInt: '-2362923768553051268972544', scale: 80 },
        { bigInt: '-12267974160000221184', scale: 80 },
      ],
      zoom: { bigInt: '74953400816107008831782912000000000000000000', scale: 80 },
      max_iter: 2000,
      smooth: true,
      fractalType: 'mandelbrot',
      fractalLabel: 'Mandelbrot: z*z + c',
      fractalDataPresetIndex: 'preset:0',
      iterationFunction: 'z*z + c',
      z0: [0, 0],
      palette: { id: 'ocean', density: '-13', rotate: '-4' },
    },
  },
  {
    label: 'location-4',
    settings: {
      center: [
        { bigInt: '8155921440659355941592456097045', scale: 104 },
        { bigInt: '-12269271421512344827669539026981', scale: 104 },
      ],
      zoom: { bigInt: '8721436129570218282297318052986880000000000000000000000000', scale: 104 },
      max_iter: 5000,
      smooth: true,
      fractalType: 'mandelbrot',
      fractalLabel: 'Mandelbrot: z*z + c',
      fractalDataPresetIndex: 'preset:0',
      iterationFunction: 'z*z + c',
      z0: [0, 0],
      palette: { id: 'original', density: '-20', rotate: '-46' },
    },
  },
  {
    label: 'location-5',
    settings: {
      center: [
        { bigInt: '-23410956663607330430', scale: 64 },
        { bigInt: '-3324627816894961532', scale: 64 },
      ],
      zoom: { bigInt: '700976274800962961408000000000', scale: 64 },
      max_iter: 2700,
      smooth: true,
      fractalType: 'mandelbrot',
      fractalLabel: 'Mandelbrot: z*z + c',
      fractalDataPresetIndex: 'preset:0',
      iterationFunction: 'z*z + c',
      z0: [0, 0],
      palette: { id: 'original', density: '-29', rotate: '-6' },
    },
  },
  {
    label: 'location-6',
    settings: {
      center: [
        { bigInt: '114702644520799825301639163', scale: 88 },
        { bigInt: '-207487518875785177551343610', scale: 88 },
      ],
      zoom: { bigInt: '37138201178561408246973726720000000000000000000', scale: 88 },
      max_iter: 1000,
      smooth: true,
      fractalType: 'mandelbrot',
      fractalLabel: 'Mandelbrot: z*z + c',
      fractalDataPresetIndex: 'preset:0',
      iterationFunction: 'z*z + c',
      z0: [0, 0],
      palette: { id: 'jewellery', density: '1', rotate: '0' },
    },
  },
  {
    label: 'location-7',
    settings: {
      center: [
        { bigInt: '0', scale: 64 },
        { bigInt: '0', scale: 64 },
      ],
      zoom: { bigInt: '18446744073709551616', scale: 64 },
      max_iter: 1000,
      smooth: true,
      fractalType: 'custom',
      fractalDataPresetIndex: 'preset:-1',
      iterationFunction: 'conj(z) * (|Re(c)| - i*|Im(c)|) + sin(Re(z) ^ 2) + ((z^c)/(z+c))^(0.1) + 0.05/(c*0.14)',
      z0: [0, 0],
      palette: { id: 'fall', density: '14', rotate: '0' },
    },
  },
]

export function getFavorites() {
  // 呼び出し側が UI を組み立てられるよう配列を返す。内部配列は直接公開しない。
  return jumpTo.map((f) => ({ label: f.label, settings: f.settings }))
}
