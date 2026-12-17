import type { ProMethod } from './api';
import { getSession } from './session';

// Двата начина за създаване на модел с едни и същи имена на всеки екран: AI моделът и инженерният режим, и двата за
// всеки профил. Стандартното сканиране е премахнато; старите му модели остават в библиотеката.

// По-старите сканирания може да са "quick" (по-малко и по-малки кадри, около 10 мин); новите никога не са.
export type Quality = 'quick' | 'detailed';

// ИИ моделът (сървър app/ai.py, app/pipeline.py EXPRESS_*). Може да се стартира само "single"; express е тук за вече
// направени с него сканирания, а edit за табелката с име.
export const PRO_INFO: Record<ProMethod, { label: string; time: string; minutes: number }> = {
  express: { label: 'Експресно', time: '~5 мин', minutes: 5 },
  edit: { label: 'Табелка с име', time: '~1–3 мин', minutes: 2 },
  single: { label: 'ИИ модел', time: '~12 мин', minutes: 12 },
  sam3: { label: 'ИИ модел', time: '~12 мин', minutes: 12 }, // старият тестов трети режим: вече същото като single
  photo: { label: 'ИИ от снимка', time: '~3 мин', minutes: 3 }, // TRELLIS ~1 мин, TripoSR на сървъра ~3 мин
};

// Инженерният режим (сървър app/cad): безплатен, детайлът се строи от измерените размери.
export const CAD_INFO = { label: 'Инженерен CAD', time: '~5 мин' };

// Кутия за предмет (сървър app/box.py): от една снимка отгоре и три мерки.
export const BOX_INFO = { label: 'Кутия', time: '~2 мин' };
export const SHELF_INFO = { label: 'Поставка за рафт', time: '~3 мин' };

/* Как е създаден моделът, за етикета в прегледа. */
export const madeWith = (ai: ProMethod | 'cad' | 'box' | 'shelf') =>
  ai === 'cad' ? CAD_INFO.label : ai === 'box' ? BOX_INFO.label : ai === 'shelf' ? SHELF_INFO.label : PRO_INFO[ai].label;

/* Дали сървърът може да прави модел от една снимка (TripoSR е инсталиран; само ясно "да" от по-нов сървър). */
export function photoAvailable(): boolean {
  const s = getSession();
  return s?.kind === 'account' && s.user.ai?.photo === true;
}

/* Дали може да се създаде AI модел: всеки влязъл профил, освен ако сървърът няма AI модела. */
export function aiAvailable(): boolean {
  const s = getSession();
  // Скрива го само ясното "не" на сървъра: профил, запазен преди сървърът да съобщи какъв AI има, не бива да го
  // скрива.
  return s?.kind === 'account' && s.user.ai?.single !== false;
}
