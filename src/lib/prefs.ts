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
  sam3: { label: 'ИИ модел (SAM 3)', time: '~11 мин', minutes: 11 },
};

// Инженерният режим (сървър app/cad): безплатен, детайлът се строи от измерените размери.
export const CAD_INFO = { label: 'Инженерен CAD', time: '~5 мин' };

/* Как е създаден моделът, за етикета в прегледа. */
export const madeWith = (ai: ProMethod | 'cad') => (ai === 'cad' ? CAD_INFO.label : PRO_INFO[ai].label);

/* Тестовият трети режим (SAM 3 в облака): само администратор и само ако сървърът има ключа за него. */
export function sam3Available(): boolean {
  const s = getSession();
  return s?.kind === 'account' && !!s.user.admin && s.user.ai?.sam3 === true;
}

/* Дали може да се създаде AI модел: всеки влязъл профил, освен ако сървърът няма AI модела. */
export function aiAvailable(): boolean {
  const s = getSession();
  // Скрива го само ясното "не" на сървъра: профил, запазен преди сървърът да съобщи какъв AI има, не бива да го
  // скрива.
  return s?.kind === 'account' && s.user.ai?.single !== false;
}
