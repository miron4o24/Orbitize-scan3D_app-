// За какъв винт е отвор с такъв диаметър. Свободен отвор: винтът минава през него (ISO 273, от точния до грубия ред);
// резба: отворът, в който се нарязва (свредлото за едрата стъпка). Само размерите, които се срещат в малки детайли.
const SCREWS: [name: string, fine: number, coarse: number, tap: number][] = [
  ['M2', 2.2, 2.6, 1.6],
  ['M2,5', 2.7, 3.1, 2.05],
  ['M3', 3.2, 3.6, 2.5],
  ['M4', 4.3, 4.8, 3.3],
  ['M5', 5.3, 5.8, 4.2],
  ['M6', 6.4, 7, 5],
  ['M8', 8.4, 10, 6.8],
  ['M10', 10.5, 12, 8.5],
];
const SLACK = 0.05; // мм: колкото греши шублерът
const TAP_SLACK = 0.08;

/* „винт M3 минава свободно; резба M4“, или null, когато диаметърът не е за нито един. */
export function screwHint(mm: number | undefined): string | null {
  if (mm === undefined) return null;
  const free = SCREWS.find(([, fine, coarse]) => mm >= fine - SLACK && mm <= coarse + SLACK);
  const tap = SCREWS.find(([, , , drill]) => Math.abs(mm - drill) <= TAP_SLACK);
  const parts = [free && `винт ${free[0]} минава свободно`, tap && `подходящ е за нарязване на резба ${tap[0]}`].filter(Boolean);
  return parts.length ? parts.join('; ') : null;
}
