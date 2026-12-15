import makeQr from 'qrcode-generator';
import { useMemo } from 'react';
import Svg, { Path, Rect } from 'react-native-svg';

// QR код на линк, нарисуван като SVG (qrcode-generator: кодирането, без родни модули). Винаги черно на бяло с
// празно поле от 4 модула около него, както иска стандартът: тъмната тема на приложението не бива да го обръща,
// иначе част от камерите не го четат. Ниво M: до 15% от кода може да е закрито или замърсено.
const QUIET = 4;

export function QrCode({ value, size }: { value: string; size: number }) {
  const { path, count } = useMemo(() => {
    const qr = makeQr(0, 'M');
    qr.addData(value);
    qr.make();
    const n = qr.getModuleCount();
    let d = '';
    for (let r = 0; r < n; r++)
      for (let c = 0; c < n; c++) if (qr.isDark(r, c)) d += `M${c + QUIET} ${r + QUIET}h1v1h-1z`;
    return { path: d, count: n + 2 * QUIET };
  }, [value]);
  return (
    <Svg width={size} height={size} viewBox={`0 0 ${count} ${count}`} accessibilityLabel="QR код на линка">
      <Rect width={count} height={count} fill="#ffffff" />
      <Path d={path} fill="#000000" />
    </Svg>
  );
}
