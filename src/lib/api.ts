import { fetch as expoFetch } from 'expo/fetch';
import { File, FileMode } from 'expo-file-system';

import { clearSession, sessionToken, type Profile } from './session';

export const API_URL = (process.env.EXPO_PUBLIC_API_URL ?? '').replace(/\/$/, '');
const WEB_URL = (process.env.EXPO_PUBLIC_WEB_URL || 'https://orbitize.bg046.com').replace(/\/$/, '');
// Заявките носят само сесийния ключ на влезлия профил. Администраторският ключ на сървъра никога не трябва да е в
// приложението: всичко в инсталационния файл може да бъде извлечено.

export type JobState =
  | 'uploading'
  | 'queued'
  | 'reconstructing'
  | 'meshing'
  | 'cleaning'
  | 'done'
  | 'failed'
  | 'cancelled';

export type Job = {
  id: string;
  state: JobState;
  received: string[];
  video_bytes: number;
  error?: string;
  report?: Report | null;
  step?: string | null; // инструментът, който работи в момента, например "camera solving"
  ahead?: number | null; // докато чака: колко са преди него, включително обработваната в момента
};

export type Report = {
  dimensions_mm: [number, number, number]; // при подразбиращата се най-дълга страна от 100 мм
  triangles: number;
  watertight: boolean;
  photos_used?: number;
  photos_total?: number;
  seconds?: number;
  object_width?: number; // медианният дял от ширината на кадъра, който заема предметът
  tips?: string[]; // съвети от сървъра, ако видеото е заснето така, че моделът страда (гладка повърхност, отблясъци)
  ai?: AiMethod | 'cad' | 'box' | 'shelf'; // създаден от AI, в инженерния режим, кутия (box) или поставка за рафт (shelf), а не сканиран
  object?: string; // какво е видял AI, на български
  real_mm?: number | null; // реалната най-дълга страна: оценка на AI или резултат от текстова промяна
  // при размер 100 мм, за оценката на печата (lib/printEstimate.ts); за по-стари сканирания: getGeometry
  volume_mm3?: number;
  area_mm2?: number;
  edit?: { prompt: string; changes: string[]; source: string | null }; // създаден чрез текстова промяна
  cad?: CadReport; // инженерният режим: детайлът, построен от измерените размери
  box?: { size_mm: [number, number, number]; item_mm: [number, number, number]; clearance_mm: number; text?: string }; // кутия за предмет
  // поставка за рафт: размерът ѝ (без хлабината до рафта) и мерките на инструментите по реда на номерата им
  shelf?: { size_mm: [number, number, number]; tools: { L: number; W: number; H: number }[]; clearance_mm: number; grid: boolean };
};

export type Geometry = { dimensions_mm: [number, number, number]; volume_mm3: number; area_mm2: number };

// ИИ моделът (сървър app/ai.py): single, изцяло на сървъра (очертанията на предмета, изрязани с ИИ във всеки кадър, в
// които се сливат измерената и ИИ дълбочината, със снимките като текстура; TripoSR от един кадър е резервен вариант).
// express: старото сканиране, за вече направени с него модели. edit: нов модел от съществуващ (табелка с име, сървър
// app/edit.py), направен от екрана за преглед. sam3: старият тестов трети режим, вече същото като single (и двата
// изрязват кадрите със SAM 3 в облака, сървър app/sam3.py).
// photo: от една снимка (сървър app/photo3d.py: Direct3D-V3 безплатно, иначе TripoSR; гърбът е предположен).
export type AiMethod = 'single' | 'sam3' | 'photo';
export type ProMethod = 'express' | 'edit' | AiMethod;
// Кой ИИ прави модела от една снимка (само собственикът избира, за сравнения; иначе сървърът пробва поред).
export type PhotoModel = 'direct3d' | 'trellis2' | 'trellis' | 'triposr';
export type Method = 'scan' | 'cad' | 'box' | 'shelf' | ProMethod; // cad: инженерният режим, box: кутия, shelf: поставка (не са сканирания)

export type ResultFormat = 'glb' | 'stl' | 'obj' | '3mf';

/* Какво казва дадена функция, когато сървърът още я няма. */
export const NOT_AVAILABLE = 'Това още не е налично. Опитайте по-късно.';

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}

// Какво се показва на потребителя при неуспех: самото съобщение, когато е написано за него (на български: от
// приложението и от сървъра), иначе обикновено изречение за вида грешка. Техническите съобщения ("Network request
// failed", "SSLHandshakeException…", английските съобщения на по-стар сървър) остават скрити.
const CYRILLIC = /[Ѐ-ӿ]/;
const OFFLINE = /network|connect|ssl|socket|timeout|timed out|abort|fetch|host|unreachable/i;

export function errorText(e: unknown): string {
  const message = e instanceof Error ? e.message : String(e);
  if (CYRILLIC.test(message)) return message;
  if (e instanceof ApiError) {
    if (e.status === 401) return 'Влезте отново в профила си.';
    if (e.status === 413) return 'Файлът е твърде голям.';
    if (e.status === 429) return 'Твърде много опити. Изчакайте малко и опитайте отново.';
    if (e.status >= 500) return 'Услугата временно не отговаря. Опитайте след малко.';
    return 'Нещо се обърка. Опитайте отново.';
  }
  if (OFFLINE.test(message)) return 'Няма връзка. Проверете интернета и опитайте отново.';
  return 'Нещо се обърка. Опитайте отново.';
}

/**
 * Неуспехът на сканиране, както го е дал сървърът, за потребителя (английското съобщение на по-стар сървър става
 * обикновено изречение).
 */
export const failureText = (error: string | undefined) =>
  error && CYRILLIC.test(error) ? error : 'Обработката не успя. Опитайте отново или заснемете ново видео.';

// Мобилните мрежи и препращането през Funnel понякога прекъсват връзката (наблюдавано: "SSLHandshakeException:
// connection closed"), затова мрежовите грешки и отговорите 5xx получават няколко тихи повторения, общо около минута.
// Другите отговори са окончателни.
const RETRY_DELAYS_MS = [1000, 2000, 4000, 8000, 15_000, 30_000];
const final = (e: unknown) => e instanceof ApiError && e.status < 500 && e.status !== 408 && e.status !== 429;

export async function retrying<T>(work: (attempt: number) => Promise<T>, isFinal = final): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await work(attempt);
    } catch (e) {
      if (isFinal(e) || attempt === RETRY_DELAYS_MS.length) throw e;
      await new Promise((resolve) => setTimeout(resolve, RETRY_DELAYS_MS[attempt]));
    }
  }
}

async function check(res: { ok: boolean; status: number; text(): Promise<string> }, what: string) {
  if (res.ok) return;
  let detail: unknown = await res.text();
  try {
    detail = JSON.parse(detail as string).detail ?? detail; // тяло на грешка от FastAPI
  } catch {}
  // Проверката на FastAPI (422) дава списък. Непознат режим значи, че сървърът е отпреди него.
  if (Array.isArray(detail)) {
    const items = detail as { type?: string; loc?: unknown[]; msg?: string }[];
    detail = items.some((d) => d.type === 'literal_error' && d.loc?.includes('method'))
      ? 'Сървърът още не поддържа този режим: трябва да се обнови.'
      : items.map((d) => `${(d.loc ?? []).slice(1).join('.')}: ${d.msg}`).join('; ');
  }
  // Сесията на профила е приключила (изход от другаде, изтрит профил): обратно към екрана за вход.
  if (res.status === 401 && sessionToken()) clearSession();
  throw new ApiError(detail ? String(detail) : `${what}: ${res.status}`, res.status);
}

const headers = (extra?: Record<string, string>): Record<string, string> => {
  const token = sessionToken();
  return { ...(token ? { Authorization: `Bearer ${token}` } : {}), ...extra };
};

/* За изображения, зареждани директно от сървъра (expo-image изпраща тези заглавки). */
export const authHeaders = () => headers();

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  if (!API_URL) throw new Error('Няма връзка. Опитайте отново.');
  const res = await fetch(`${API_URL}${path}`, {
    method,
    headers: headers(body ? { 'Content-Type': 'application/json' } : undefined),
    body: body ? JSON.stringify(body) : undefined,
  });
  await check(res, `${method} ${path}`);
  return (await res.json()) as T;
}

// accounts: сървърът има база данни с профили (вход с имейл и парола); google_client_id: входът с Google е настроен с
// този уеб клиент. Сървъри отпреди профилите отговарят само с { ok }.
export type Health = { ok: boolean; accounts?: boolean; database?: string; google_client_id?: string | null };
export const health = () => call<Health>('GET', '/health');
export const createJob = () => call<Job>('POST', '/jobs');
export const getJob = (id: string) => call<Job>('GET', `/jobs/${id}`);
// quality: сървъри отпреди бързите сканирания го пренебрегват и обработват с пълни детайли. method: AI модел.
export const startJob = (
  id: string,
  params: {
    flat_base: boolean;
    video_bytes?: number;
    quality?: 'quick' | 'detailed';
    method?: Method;
    extend?: string;
    ai_model?: PhotoModel;
  },
) => call<Job>('POST', `/jobs/${id}/start`, params);
export const cancelJob = (id: string) => call<Job>('DELETE', `/jobs/${id}`);

// Последните редове от дневника на обработката на сървъра, показвани при неуспешно сканиране.
export async function getLog(id: string, lines = 40) {
  const res = await fetch(`${API_URL}/jobs/${id}/log?lines=${lines}`, { headers: headers() });
  await check(res, 'log');
  return res.text();
}

// Повторението е безопасно за всяко име на файл, така че повторен опит изпраща само това, което липсва в `received`.
export const uploadPhoto = (jobId: string, file: File) =>
  retrying(async () => {
    const res = await expoFetch(`${API_URL}/jobs/${jobId}/photos/${file.name}`, {
      method: 'PUT',
      headers: headers({ 'Content-Type': 'image/jpeg' }),
      body: file,
    });
    await check(res, `upload ${file.name}`);
  });

// Очертанието на предмета от снимката точно преди записа за AI модел (сървър app/silhouette.py): по него се рисуват
// точките на екрана за заснемане. rows: отдолу нагоре, ляво и дясно като дял от ширината (null: празен ред). plain:
// повърхността под предмета е без шарка (по-стар сървър: false). null при какъвто и да е проблем (по-стар сървър,
// няма предмет, няма връзка): тогава точките остават общ цилиндър.
export type ObjectShape = { aspect: number; rows: ([number, number] | null)[]; plain: boolean };

export async function objectShape(photo: File): Promise<ObjectShape | null> {
  try {
    const res = await expoFetch(`${API_URL}/outline`, {
      method: 'POST',
      headers: headers({ 'Content-Type': 'image/jpeg' }),
      body: photo,
    });
    if (!res.ok) return null;
    const r = (await res.json()) as { found: boolean } & Partial<ObjectShape>;
    return r.found && r.aspect && r.rows?.some(Boolean) ? { aspect: r.aspect, rows: r.rows, plain: r.plain === true } : null;
  } catch {
    return null;
  }
}

// Положението на телефона по време на записа (src/lib/motion.ts). Сървър без тази крайна точка (404) просто минава
// без него.
export async function uploadMotion(jobId: string, file: File) {
  const body = await file.text();
  await retrying(async () => {
    const res = await fetch(`${API_URL}/jobs/${jobId}/motion`, {
      method: 'PUT',
      headers: headers({ 'Content-Type': 'application/json' }),
      body,
    });
    if (res.status === 404 || res.status === 405) return;
    await check(res, 'upload motion');
  });
}

const VIDEO_CHUNK_BYTES = 8 * 1024 * 1024;

// Продължава от `from` (video_bytes на сървъра). Частите пазят паметта постоянна, а прекъсната връзка струва само
// една част.
export async function uploadVideo(jobId: string, file: File, from: number, onProgress: (sent: number) => void) {
  const handle = file.open(FileMode.ReadOnly);
  try {
    let sent = from;
    while (sent < file.size) {
      const next = sent;
      sent = await retrying(async (attempt) => {
        // Част, чийто отговор се е загубил, може все пак да е пристигнала: продължаваме от това, което сървърът има.
        const at = attempt ? (await getJob(jobId)).video_bytes : next;
        if (at >= file.size) return at;
        handle.offset = at;
        const chunk = handle.readBytesSync(Math.min(VIDEO_CHUNK_BYTES, file.size - at));
        const res = await expoFetch(`${API_URL}/jobs/${jobId}/video?offset=${at}`, {
          method: 'PUT',
          headers: headers({ 'Content-Type': 'application/octet-stream' }),
          body: chunk,
        });
        await check(res, 'upload video');
        return at + chunk.length;
      });
      onProgress(sent);
    }
  } finally {
    handle.close();
  }
}

// GLB файлове с текстура от снимките (екранът за преглед я декодира през expo-gl: lib/photoTexture.ts). Сървърът
// изпраща текстурата само при заявка, защото по-стари версии на приложението се провалят при изображения в GLB.
// smooth: допълнителни заглаждания (1-3) на файла за печат, които махат вълните от сканирането.
export const resultUrl = (jobId: string, format: ResultFormat, longestMm?: number, smooth?: number) => {
  const query = [longestMm && `longest_mm=${longestMm}`, format === 'glb' && 'texture=true', smooth && `smooth=${smooth}`]
    .filter(Boolean)
    .join('&');
  return `${API_URL}/jobs/${jobId}/result.${format}${query ? `?${query}` : ''}`;
};

export const downloadResult = (jobId: string, format: ResultFormat, dest: File, longestMm?: number, smooth?: number) =>
  retrying(() =>
    File.downloadFileAsync(resultUrl(jobId, format, longestMm, smooth), dest, { headers: headers(), idempotent: true }),
  );

// Обем и повърхност за оценката на печата, за сканирания с отчет отпреди те да бъдат включени в него.
export const getGeometry = (jobId: string) => call<Geometry>('GET', `/jobs/${jobId}/geometry`);

// Нов модел, създаден от този, стоящ върху плочка с име.
export const nameplateModel = (jobId: string, text: string, shape: 'round' | 'square', longestMm: number, title: string) =>
  call<Job>('POST', `/jobs/${jobId}/nameplate`, { text, shape, longest_mm: longestMm, title });

// Готово за принтера (сървър app/printing.py): как би се разположил и разрязал моделът и файловете.
export type PrintPlan = { parts: number; support_before: number; support_after: number; turned: boolean; size_mm: [number, number, number] };
type BedSize = readonly [number, number, number];
export const printPlan = (jobId: string, longestMm: number, [x, y, z]: BedSize) =>
  call<PrintPlan>('POST', `/jobs/${jobId}/print/plan`, { longest_mm: longestMm, bed_x: x, bed_y: y, bed_z: z });
export const downloadPrintZip = (jobId: string, longestMm: number, [x, y, z]: BedSize, dest: File) =>
  retrying(() =>
    File.downloadFileAsync(`${API_URL}/jobs/${jobId}/print.zip?longest_mm=${longestMm}&bed_x=${x}&bed_y=${y}&bed_z=${z}`, dest, {
      headers: headers(),
      idempotent: true,
    }),
  );

// Видеото със завъртане за споделяне: заявява се, докато стане готово (сървърът го прави за минута-две), после се
// изтегля.
const SPIN_POLL_MS = 4000;
const SPIN_MOST_MS = 8 * 60 * 1000;
export async function downloadSpin(jobId: string, dest: File) {
  const begun = Date.now();
  while (!(await retrying(() => call<{ ready: boolean }>('POST', `/jobs/${jobId}/spin`))).ready) {
    if (Date.now() - begun > SPIN_MOST_MS) throw new Error('Видеото не се получи. Опитайте отново.');
    await new Promise((resolve) => setTimeout(resolve, SPIN_POLL_MS));
  }
  return retrying(() => File.downloadFileAsync(`${API_URL}/jobs/${jobId}/spin.mp4`, dest, { headers: headers(), idempotent: true }));
}

// "Вашият модел е готов" на този телефон (lib/push.ts).
export const savePushToken = (token: string) => call<{ ok: boolean }>('PUT', '/me/push-token', { token });
export const forgetPushToken = (token: string) => call<{ ok: boolean }>('POST', '/me/push-token/forget', { token });

export const thumbUrl = (jobId: string) => `${API_URL}/jobs/${jobId}/thumb.jpg`;
// Страницата с модела в 3D и AR е на уебсайта (website/ar.html), не на адреса на сървъра.
export const shareUrl = (slug: string) => `${WEB_URL}/ar.html?m=${slug}`;

// --- Профили -------------------------------------------------------------------------------------------------------

export const signInWithIdToken = (idToken: string) =>
  call<{ token: string; user: Profile }>('POST', '/auth/google', { id_token: idToken });
// Вход или регистрация: сесия, или (профил, чийто имейл още не е потвърден) кодът е изпратен на имейла.
export type AuthResult = { token: string; user: Profile } | { verify: true; email: string };
export const register = (email: string, password: string, name: string) => call<AuthResult>('POST', '/auth/register', { email, password, name });
export const login = (email: string, password: string) => call<AuthResult>('POST', '/auth/login', { email, password });
export const verifyEmail = (email: string, code: string) => call<{ token: string; user: Profile }>('POST', '/auth/verify', { email, code });
export const resendCode = (email: string) => call<{ ok: boolean }>('POST', '/auth/resend', { email });
export const endSession = () => call<{ ok: boolean }>('POST', '/auth/logout');
export const getMe = () => call<Profile>('GET', '/me');
export const renameMe = (name: string) => call<Profile>('PATCH', '/me', { name });
export const deleteAccount = () => call<{ ok: boolean }>('DELETE', '/me');
export const removeAvatar = () => call<Profile>('DELETE', '/me/avatar');
export const avatarUrl = (version: number) => `${API_URL}/me/avatar.jpg?v=${version}`;

export async function uploadAvatar(file: File) {
  const res = await expoFetch(`${API_URL}/me/avatar`, {
    method: 'PUT',
    headers: headers({ 'Content-Type': 'image/jpeg' }),
    body: file,
  });
  await check(res, 'upload photo');
  return (await res.json()) as Profile;
}

/* Сканиране, запазено в профила (на всеки телефон). */
export type ServerScan = {
  id: string; // номерът на задачата
  title: string;
  created: number; // секунди по Unix
  state: JobState;
  error?: string | null;
  report?: Report | null;
  step?: string | null;
  share: string | null; // номерът на публичния линк, докато е споделено
  published?: number | null; // секунди по Unix, откакто е в общността (сървъри отпреди нея го пропускат)
  thumb: boolean;
};

export const listMyScans = () => call<ServerScan[]>('GET', '/me/scans');
export const renameScan = (jobId: string, title: string) => call<ServerScan>('PATCH', `/me/scans/${jobId}`, { title });
// longestMm: реалният размер, в който страницата на линка показва модела в AR (детайл от инженерния режим: точният).
export const shareScan = (jobId: string, longestMm?: number) =>
  call<{ share: string }>('POST', `/me/scans/${jobId}/share`, longestMm ? { longest_mm: longestMm } : undefined);
// Подписани линкове към модела в реален размер за AR (сървър app/ar.py): `url` е самият GLB за Scene Viewer, `page` е
// страницата с model-viewer в браузъра. Изтичат след няколко часа.
export const arLink = (jobId: string, longestMm: number) =>
  call<{ url: string; page: string; expires: number; longest_mm: number }>('POST', `/jobs/${jobId}/ar`, { longest_mm: longestMm });
export const unshareScan = (jobId: string) => call<{ share: null }>('DELETE', `/me/scans/${jobId}/share`);
export const claimScans = (jobIds: string[]) => call<{ claimed: string[] }>('POST', '/me/scans/claim', { job_ids: jobIds });

// --- Общност --- Завършени сканирания, публикувани от собствениците им за всички влезли потребители (сървър
// app/community.py).

// level: от точките им (сървъри отпреди точките го пропускат).
export type Author = { id: string; name: string; has_avatar: boolean; google_picture: string | null; level?: number };

export type Post = {
  id: string; // номерът на задачата
  title: string;
  published: number; // секунди по Unix
  longest_mm: number; // реалният размер, зададен от автора
  likes: number;
  liked: boolean; // by me
  mine: boolean;
  dimensions_mm: [number, number, number] | null; // при най-дълга страна от 100 мм
  triangles: number | null;
  author: Author;
};

export type PostSort = 'new' | 'top';

// Сървър отпреди общността отговаря за тези пътища със стандартното "Not Found" на FastAPI.
async function community<T>(method: string, path: string, body?: unknown): Promise<T> {
  try {
    return await call<T>(method, path, body);
  } catch (e) {
    if (e instanceof ApiError && (e.status === 405 || (e.status === 404 && e.message === 'Not Found')))
      throw new ApiError(NOT_AVAILABLE, e.status);
    throw e;
  }
}

export const communityFeed = (sort: PostSort, offset = 0) =>
  community<{ posts: Post[]; next: number | null }>('GET', `/community?sort=${sort}&offset=${offset}`);
export const getPost = (id: string) => community<Post>('GET', `/community/${id}`);
export const publishScan = (jobId: string, title: string, longestMm: number) =>
  community<Post>('POST', `/me/scans/${jobId}/publish`, { title, longest_mm: longestMm });
export const unpublishScan = (jobId: string) => community<{ published: null }>('DELETE', `/me/scans/${jobId}/publish`);
export const likePost = (id: string, on: boolean) =>
  community<{ likes: number; liked: boolean }>(on ? 'PUT' : 'DELETE', `/community/${id}/like`);
export const reportPost = (id: string, reason: string) => community<{ ok: boolean }>('POST', `/community/${id}/report`, { reason });
export const postThumbUrl = (id: string) => `${API_URL}/community/${id}/thumb.jpg`;
export const authorPhotoUrl = (userId: string) => `${API_URL}/community/authors/${userId}/avatar.jpg`;

// Снимки на модел от общността, отпечатан в реалността.
export type PrintPhoto = { id: string; name: string; created: number; mine: boolean; can_remove: boolean };
export const listPrintPhotos = (id: string) => community<PrintPhoto[]>('GET', `/community/${id}/prints`);
export const printPhotoUrl = (photoId: string) => `${API_URL}/community/prints/${photoId}.jpg`;
export const removePrintPhoto = (photoId: string) => community<{ ok: boolean }>('DELETE', `/community/prints/${photoId}`);
export const reportPrintPhoto = (photoId: string) => community<{ ok: boolean }>('POST', `/community/prints/${photoId}/report`);
export async function uploadPrintPhoto(id: string, file: File) {
  const res = await expoFetch(`${API_URL}/community/${id}/prints`, {
    method: 'PUT',
    headers: headers({ 'Content-Type': 'image/jpeg' }),
    body: file,
  });
  await check(res, 'upload photo');
}

export const downloadPost = (id: string, dest: File) =>
  retrying(() => File.downloadFileAsync(`${API_URL}/community/${id}/model.glb`, dest, { headers: headers(), idempotent: true }));

// --- Тест за здравина --- Сървърът изчислява всеки вид тест веднъж за модел (сървър app/stress.py): при най-дълга
// страна ref_mm и за 1 кг (собствено тегло: при 1 г/см³). lib/stress.ts го мащабира към избраните тегло, височина,
// материал и размер.

export type StressCase = 'top' | 'hang' | 'side' | 'drop';
export type Vec3 = [number, number, number];

export type StressSummary = {
  case: StressCase;
  ref_mm: number;
  max_mpa: number; // най-високото напрежение, MPa
  weak: Vec3; // къде е то: координати в модела (мм, y нагоре) при ref_mm
  volume_cm3: number; // при ref_mm
  sag_m?: number; // drop: средното провисване от собственото тегло при 1 GPa и 1 г/см³
  load_at?: Vec3; // останалите: къде действа силата и в каква посока
  load_dir?: Vec3;
  elements: number;
  pitch_mm: number;
  dropped: number; // дял от модела, твърде тънък, за да се закрепи, затова не е тестван
};

/* Собствените сканирания по номера на задачата; публикациите в общността по техния номер. */
export type StressSource = 'scan' | 'post';
const stressPath = (id: string, source: StressSource, kind: StressCase) =>
  `${source === 'post' ? `/community/${id}` : `/jobs/${id}`}/stress/${kind}`;

// Първата заявка за даден вид го изчислява на сървъра (до минута). При прекъсната връзка се опитва отново: сървърът
// така или иначе го довършва, а следващият опит го получава веднага.
export async function stressSummary(id: string, source: StressSource, kind: StressCase) {
  try {
    return await retrying(() => call<StressSummary>('GET', stressPath(id, source, kind)));
  } catch (e) {
    if (e instanceof ApiError && (e.status === 405 || (e.status === 404 && e.message === 'Not Found')))
      throw new ApiError(NOT_AVAILABLE, e.status);
    throw e;
  }
}

// Моделът с напрежението за всеки връх (атрибут "_stress", MPa при размера и натоварването от обобщението).
export const downloadStressModel = (id: string, source: StressSource, kind: StressCase, dest: File) =>
  retrying(() => File.downloadFileAsync(`${API_URL}${stressPath(id, source, kind)}/model.glb`, dest, { headers: headers(), idempotent: true }));

// --- Точки, нива, значки, седмични предизвикателства (сървър app/progress.py)
// ---------------------------------------

export type Badge = {
  id: string;
  title: string;
  description: string;
  icon: string; // име на икона от Ionicons
  target: number;
  progress: number;
  unlocked: boolean;
  unlocked_at: number | null; // секунди по Unix
};

export type Challenge = { id: string; title: string; icon: string; target: number; progress: number; points: number; done: boolean };

export type Level = { number: number; name: string; from: number; to: number }; // точките, от които започва това ниво и следващото

export type Progress = {
  points: number;
  points_week: number;
  level: Level;
  badges: Badge[];
  challenges: { week: string; ends: number; items: Challenge[] }; // ends: секунди по Unix
  recent: { kind: string; label: string; points: number; created: number }[];
};

export const getProgress = () => call<Progress>('GET', '/me/progress');

// --- Инженерният режим: мерене по указания (сървър app/cad) ---------------------------------------------------------
// До шест снимки (top.jpg задължително; front, back, right, left, bottom по желание) се качват с uploadPhoto. Сървърът
// ги чете (cadRead), казва кои общи размери да се измерят (всеки с линия върху снимка), после с тях предлага
// описание на детайла (cadAssemble), в което всеки размер е въпрос с оценка от снимките. Моделът е само от числата.

export type CadPhoto = 'top' | 'front' | 'back' | 'right' | 'left' | 'bottom';
export type CadOverallId = 'L' | 'W' | 'H' | 'D';
export type CadOverall = {
  id: CadOverallId;
  name: string;
  ask: string;
  hint: string;
  photo: CadPhoto | null; // снимката с линията (null: схема)
  guess?: { of: CadOverallId; k: number }; // по снимката размерът е около k пъти вече измерения `of`
};
export type CadPlan = {
  photos: CadPhoto[];
  overall: CadOverall[];
  warnings: string[];
  stamp: string;
};
export type CadDimKind = 'length' | 'position' | 'diameter' | 'radius';
export type CadDim = {
  v: number | null;
  est: number | null; // оценката от снимките (null: няма, трябва да се измери)
  src: 'measured' | 'photo' | 'skipped';
  name: string;
  ask: string;
  hint: string;
  kind: CadDimKind;
  optional: boolean;
  hidden?: boolean;
};
// split: граница между две части (капачка и тяло); layer: цялата стена е по-ниска, без издатините по нея
export type CadFeatureType = 'hole' | 'rect' | 'slot' | 'fillet' | 'chamfer' | 'split' | 'layer';
export type CadFeature = { id: string; t: CadFeatureType; d?: string; depth?: string; face?: string; thread?: string; open?: Record<string, string>; keep?: boolean }; // open: канал до стената, keep: издатина, а не отвор
export type CadDesign = {
  kind: 'block' | 'turned';
  dims: Record<string, CadDim>;
  features: CadFeature[];
  notes: string[];
  flips?: Partial<Record<'side' | 'end', [boolean, boolean]>>; // обръщане на ръка на изгледите отпред и отстрани
  relief?: 'on' | 'off'; // релефът от снимките (без него: има); 'off' от превключвателя при проверката
  [key: string]: unknown; // нивата и изгледите: приложението само ги връща на сървъра
};
export type CadQuestion = {
  id: string;
  name: string;
  ask: string;
  hint: string;
  est: number | null;
  value: number | null;
  src: CadDim['src'];
  main?: boolean; // мести много от детайла: пита се първо; false: по желание (без него: по-стар сървър, всички са главни)
  optional: boolean;
  unsure?: boolean; // дъното не се вижда на снимките: оценката може да е далеч (защо - в hint)
  kind: CadDimKind;
};
export type CadItem = { id: string; text: string; view?: string | null; kind: 'body' | 'view' | CadFeatureType };
export type CadState = {
  design: CadDesign;
  items: CadItem[];
  questions: CadQuestion[];
  notes: string[];
  warnings: string[];
  views: CadPhoto[]; // снимките, които има
  stamp: string; // за картинките: нова стойност при всяка промяна
};
export type CadFace = 'top' | 'bottom' | 'front' | 'back' | 'left' | 'right';
export type CadEdges = 'vertical' | 'top' | 'bottom' | 'all' | 'ends';
export type CadAdd = {
  t: CadFeatureType;
  face?: CadFace;
  through?: boolean;
  centered?: [boolean, boolean];
  edges?: CadEdges;
  thread?: string;
};
export type CadOp =
  | { values: Record<string, number | null> }
  | { remove: string }
  | { add: CadAdd }
  | { through: [string, boolean] }
  | { flip: [CadPhoto, 0 | 1] } // обръща изгледа на тази снимка (и на противоположната) ляво-дясно или горе-долу
  | { relief: 'on' | 'off' }; // релефът от снимките (монета, надпис): по подразбиране има
export type CadReport = {
  size_mm: [number, number, number];
  volume_mm3: number;
  kind: 'block' | 'turned';
  measured: number;
  estimated: number;
  estimated_names: string[];
  elements: string[];
  adjusted?: string[]; // радиусите, свити, за да се съберат дъгите (по-старите отчети нямат)
  cut_mm?: number | null; // пластина: дебелината на листа, от който може да се изреже (файлът cut.dxf)
  relief?: { name: string; relief: boolean; height_mm?: number }[]; // горното и долното лице (празно: няма снимки или е изключен)
};
// Проверката на построения детайл по една от снимките му (сървър app/cad/check.py).
export type CadChecked = {
  photo: CadPhoto;
  title: string; // отгоре, отпред...
  off: number; // средно толкова мм е очертанието на детайла от това на снимката
  worst: number; // мм, без 2% от очертанието
  within: number; // дял от очертанието в рамките на 1% от размера
  differs: boolean; // има място, на което детайлът не е като на снимката (в червено на картинката)
  shown: number; // дял от очертанието, на който снимката е ясна
};
export type CadCheck = { photos: CadChecked[]; stamp: string };
export type CadFile = 'part.step' | 'part.py' | 'part.stl' | 'part.glb' | 'drawing.pdf' | 'drawing.dxf' | 'drawing.png' | 'cut.dxf';

// Четенето на снимките след престой на сървъра е дълга заявка (моделите се зареждат наново): прекъсната връзка или
// временно недостъпен сървър (502-504, докато се рестартира) не бива да проваля детайла, а заявката се повтаря. Всички
// заявки на инженерния режим могат да се повторят: сървърът чете от кеша и строи същото. Грешка 500 е окончателна (би
// се повторила същата).
const cadFinal = (e: unknown) => e instanceof ApiError && ![408, 429, 502, 503, 504].includes(e.status);
const cadCall = <T>(method: string, path: string, body?: unknown) => retrying(() => call<T>(method, path, body), cadFinal);

export const cadPrepare = (jobId: string) => call<{ ready: CadPhoto[] }>('POST', `/jobs/${jobId}/cad/prepare`);
// flat: плосък детайл (кука, пластина) само със снимки отгоре и отдолу: една дебелина навсякъде.
// Готовият пример: нова задача с вече качени снимки на пробен детайл и общите му мерки (сървър examples/bracket).
export type CadExample = { job: Job; name: string; about: string; sizes: Partial<Record<CadOverallId, number>> };
export const cadExample = () => cadCall<CadExample>('POST', '/jobs/example', {});
export const cadRead = (jobId: string, flat = false) => cadCall<CadPlan>('POST', `/jobs/${jobId}/cad/read`, { flat });
export const cadAssemble = (jobId: string, sizes: Partial<Record<CadOverallId, number>>, flat = false) =>
  cadCall<CadState>('POST', `/jobs/${jobId}/cad/read`, { ...sizes, flat });
export const cadEdit = (jobId: string, design: CadDesign, op: CadOp) =>
  cadCall<CadState>('POST', `/jobs/${jobId}/cad/edit`, { design, op });
export const cadBuild = (jobId: string, design: CadDesign) =>
  cadCall<Job>('POST', `/jobs/${jobId}/cad/build`, { design });
// Кутия за предмет (сървър app/box.py) от снимката отгоре (качена и прочетена като в инженерния режим) и мерките на
// предмета в мм: задачата става готов модел с основата и капака един до друг. text: надпис, гравиран в капака (по желание).
export const boxBuild = (jobId: string, sizes: { L: number; W: number; H: number; text?: string }) =>
  cadCall<Job>('POST', `/jobs/${jobId}/box`, sizes);

// Поставка за рафт с гнезда за инструменти (сървър app/shelf.py): снимката отгоре се качва като top.jpg, сървърът
// намира инструментите (номерирани) и мащаба от листа на квадратчета, ако има. Докосване поправя: върху очертание
// го маха, другаде изрязва пропуснатия инструмент. После мерките (на рафта и на всеки инструмент), подредбата, която
// потребителят мести (x, y: мм от долния ляв ъгъл; turn: градуси около началото на формата), и поставката.
export type ShelfFound = { tools: { i: number; L?: number; W?: number }[]; grid: boolean; stamp: number };
export type ShelfSizes = { L?: number; W?: number; H: number };
export type ShelfSpot = { turn: number; x: number; y: number };
export type ShelfLayout = { size: [number, number]; edge: number; gap: number; tools: ({ shape: [number, number][] } & ShelfSpot)[] };
export const shelfRead = (jobId: string) => cadCall<ShelfFound>('POST', `/jobs/${jobId}/shelf/read`);
// Без повторение: повторено докосване би махнало току-що добавения инструмент.
export const shelfTap = (jobId: string, x: number, y: number) => call<ShelfFound>('POST', `/jobs/${jobId}/shelf/tap`, { x, y });
export const shelfOutlineUrl = (jobId: string, stamp: string) => `${API_URL}/jobs/${jobId}/shelf/outline.jpg?s=${stamp}`;
export const shelfToolUrl = (jobId: string, tool: number, stamp: string) => `${API_URL}/jobs/${jobId}/shelf/tool/${tool}.jpg?s=${stamp}`;
export const shelfLayout = (jobId: string, L: number, W: number, tools: ShelfSizes[]) =>
  cadCall<ShelfLayout>('POST', `/jobs/${jobId}/shelf/layout`, { L, W, tools });
export const shelfCheck = (jobId: string, L: number, W: number, tools: ShelfSizes[], spots: ShelfSpot[]) =>
  call<{ bad: number[] }>('POST', `/jobs/${jobId}/shelf/check`, { L, W, tools, spots });
export const shelfBuild = (jobId: string, L: number, W: number, tools: ShelfSizes[], spots: ShelfSpot[]) =>
  cadCall<Job>('POST', `/jobs/${jobId}/shelf`, { L, W, tools, spots });
export const cadQuestionUrl = (jobId: string, dim: string, stamp: string) => `${API_URL}/jobs/${jobId}/cad/question/${dim}.png?s=${stamp}`;
export const cadPhotoUrl = (jobId: string, photo: CadPhoto, stamp: string) => `${API_URL}/jobs/${jobId}/cad/photo/${photo}.jpg?s=${stamp}`;
// Снимката с очертанието, изрязано от нея (за проверка преди мерките), и поправката му с докосване: точки x, y от 0 до 1
// върху снимката; трето число 0 - "това не е предметът". Без точки: отново автоматичното.
export type CadPoint = [number, number] | [number, number, 0];
export const cadOutlineUrl = (jobId: string, photo: CadPhoto, stamp: string) => `${API_URL}/jobs/${jobId}/cad/outline/${photo}.jpg?s=${stamp}`;
export const cadRetrace = (jobId: string, photo: CadPhoto, points: CadPoint[]) =>
  cadCall<{ ok: boolean }>('POST', `/jobs/${jobId}/cad/outline/${photo}`, { points });
// Кой отвор (джоб, канал) е докоснат на снимката с очертанието (x, y от 0 до 1): за махане на лъжлив отвор.
export const cadTap = (jobId: string, photo: CadPhoto, x: number, y: number) =>
  call<{ id: string | null; text?: string }>('POST', `/jobs/${jobId}/cad/tap/${photo}`, { x, y });
// Прави се при първото отваряне (около 5 секунди на снимка); след това е запазена.
export const cadCheck = (jobId: string) => cadCall<CadCheck>('GET', `/jobs/${jobId}/cad/check`);
export const cadCheckUrl = (jobId: string, photo: CadPhoto, stamp: string) => `${API_URL}/jobs/${jobId}/cad/check/${photo}.jpg?s=${stamp}`;
export const downloadCadPreview = (jobId: string, dest: File) =>
  retrying(() => File.downloadFileAsync(`${API_URL}/jobs/${jobId}/cad/preview.glb`, dest, { headers: headers(), idempotent: true }));
export const downloadCadFile = (jobId: string, name: CadFile, dest: File) =>
  retrying(() => File.downloadFileAsync(`${API_URL}/jobs/${jobId}/cad/file/${name}`, dest, { headers: headers(), idempotent: true }));

// --- Администриране (сървър app/admin.py): само за собственика и администраторите --------------------------------------

export type AdminOverview = {
  users: { total: number; new_week: number; active_week: number; unverified: number; blocked: number; admins: number };
  jobs: { total: number; done: number; working: number; queued: number; uploading: number; failed_week: number };
  community: { published: number; reported: number };
  server: { disk_free_gb: number; disk_total_gb: number; database: string; mail: boolean; version: string };
  me: { owner: boolean };
};

export type AdminUser = {
  id: string;
  name: string;
  email: string;
  created: number; // секунди по Unix
  last_seen: number | null;
  scans: number;
  verified: boolean;
  blocked: boolean;
  admin: boolean;
  owner: boolean;
  google: boolean; // влиза с Google, а не с имейл и парола
  has_avatar: boolean;
  google_picture: string | null;
};

export type AdminScan = {
  id: string;
  title: string;
  created: number;
  state: JobState;
  error?: string | null;
  method?: string | null;
  published: number | null;
  thumb: boolean;
};

export type AdminUserDetail = AdminUser & { sessions: number; scans_list: AdminScan[]; is_me: boolean };
export type AdminFilter = 'all' | 'blocked' | 'admins' | 'unverified';
export type AdminJob = {
  id: string;
  state: JobState;
  step?: string | null;
  error?: string | null;
  created: number;
  title: string;
  user: { id: string; name: string } | null;
  method?: string | null;
  seconds?: number | null;
};
export type AdminReport = { id: string; title: string; author: string; reasons: string[]; reports: number; hidden: boolean };
export type MailStatus = { configured: boolean; user: string | null };

export const adminOverview = () => call<AdminOverview>('GET', '/manage/overview');
export const adminUsers = (q: string, show: AdminFilter, offset = 0) =>
  call<{ total: number; users: AdminUser[]; next: number | null }>(
    'GET',
    `/manage/users?q=${encodeURIComponent(q)}&show=${show}&offset=${offset}`,
  );
export const adminUser = (id: string) => call<AdminUserDetail>('GET', `/manage/users/${id}`);
export const adminChangeUser = (id: string, change: Partial<Pick<AdminUser, 'blocked' | 'admin' | 'verified' | 'name'>>) =>
  call<AdminUserDetail>('PATCH', `/manage/users/${id}`, change);
export const adminSignOutUser = (id: string) => call<{ ended: number }>('POST', `/manage/users/${id}/signout`);
export const adminDeleteUser = (id: string) => call<{ ok: boolean }>('DELETE', `/manage/users/${id}`);
export const adminAvatarUrl = (id: string) => `${API_URL}/manage/users/${id}/avatar.jpg`;
export const adminJobs = (show: 'active' | 'failed' | 'all') => call<AdminJob[]>('GET', `/manage/jobs?show=${show}`);
export const adminDeleteJob = (id: string) => call<Job>('DELETE', `/jobs/${id}`);
export const adminReports = () => call<AdminReport[]>('GET', '/manage/reports');
export const adminKeepPost = (id: string) => call<{ ok: boolean }>('POST', `/admin/community/${id}/keep`);
export const adminRemovePost = (id: string) => call<{ published: null }>('DELETE', `/admin/community/${id}`);
export const adminMail = () => call<MailStatus>('GET', '/manage/mail');
export const adminTestMail = () => call<{ sent_to: string }>('POST', '/manage/mail/test');
