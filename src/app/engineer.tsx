import { useCameraPermissions } from 'expo-camera';
import { Directory, File, Paths } from 'expo-file-system';
import { useKeepAwake } from 'expo-keep-awake';
import { router, useLocalSearchParams } from 'expo-router';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Measure, mmText } from '@/components/cad/Measure';
import { Outlines } from '@/components/cad/Outlines';
import { Photos } from '@/components/cad/Photos';
import { Review } from '@/components/cad/Review';
import { SHOTS, Shoot } from '@/components/cad/Shoot';
import { Button, Card, ErrorText, Header, Screen, Section, Small } from '@/components/ui';
import {
  cadAssemble,
  cadBuild,
  cadEdit,
  cadExample,
  cadPrepare,
  cadRead,
  cancelJob,
  createJob,
  errorText,
  retrying,
  uploadPhoto,
  type CadExample,
  type CadOp,
  type CadOverall,
  type CadOverallId,
  type CadPhoto,
  type CadPlan,
  type CadQuestion,
  type CadState,
} from '@/lib/api';
import { CAD_INFO } from '@/lib/prefs';
import { createScan, getScan, modelFile, updateScan } from '@/lib/scans';
import { currentUserId } from '@/lib/session';
import { font, makeStyles, palettes, space } from '@/theme';
import { showDialog } from '@/lib/dialog';

// Инженерният режим: мерене по указания (сървър app/cad). Снимките казват какво има (очертания, стъпала, отвори),
// шублерът казва колко е голямо, а моделът се строи само от числата.
// 1. До шест снимки отгоре, всяка с друга страна на предмета нагоре (качват се и се четат, докато се снима).
// 2. Преглед на снимките. 3. Проверка на очертанията (поправка с докосване). 4. Общите размери, всеки с линия
// върху снимката. 5. "Какво виждам" с 3D по оценките. 6. Главните мерки, по една, с линия върху снимката; после
// моделът се строи или се уточняват и малките. 7. Моделът и файловете.
// С ?scan=<id> се отваря построен детайл за промяна на мерките или елементите.

type Phase = 'intro' | 'shoot' | 'photos' | 'reading' | 'outlines' | 'overall' | 'review' | 'measure' | 'more' | 'building';

// Плосък детайл (кука, пластина, шайба): отстрани няма какво да се види (и не стои изправен), затова само отгоре и
// отдолу; сървърът го прави с една дебелина навсякъде и пита за заобляне на ръбовете.
const ALL_SHOTS: CadPhoto[] = SHOTS.map((x) => x.photo);
const GUESS_ASK = 1.1; // мярка, различна от снимката с повече от 10%: "сигурни ли сте?"
const FLAT_SHOTS: CadPhoto[] = ['top', 'bottom'];

export default function Engineer() {
  useKeepAwake();
  const { scan: editId } = useLocalSearchParams<{ scan?: string }>();
  const editing = editId ? getScan(editId) : null;
  const s = useStyles();
  const [permission, requestPermission] = useCameraPermissions();
  const [folder] = useState(() => {
    const d = new Directory(Paths.cache, `cad-${Date.now().toString(36)}`);
    d.create({ intermediates: true, idempotent: true });
    return d;
  });
  const [phase, setPhase] = useState<Phase>(editing ? 'reading' : 'intro');
  const [shot, setShot] = useState(0);
  const [single, setSingle] = useState(false); // снимане отново на една снимка от прегледа
  const [flat, setFlat] = useState(false);
  const order = flat ? FLAT_SHOTS : ALL_SHOTS;
  const [photos, setPhotos] = useState<Partial<Record<CadPhoto, File>>>({});
  const [uploading, setUploading] = useState(0);
  const [jobId, setJobId] = useState<string | null>(editing?.jobId ?? null);
  const [example, setExample] = useState<CadExample | null>(null); // готовият пример вместо собствени снимки
  const [plan, setPlan] = useState<CadPlan | null>(null);
  const [oi, setOi] = useState(0);
  const [sizes, setSizes] = useState<Partial<Record<CadOverallId, number>>>({});
  const [state, setState] = useState<CadState | null>(null);
  const [asked, setAsked] = useState<CadQuestion[]>([]);
  const [qi, setQi] = useState(0);
  const [answers, setAnswers] = useState<Record<string, number | null>>({});
  const main = asked.filter((q) => q.main !== false).length; // първите толкова са главните
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const finished = useRef(false);
  const jobRef = useRef<string | null>(null);
  const queue = useRef<Promise<void>>(Promise.resolve());
  const failed = useRef<Set<CadPhoto>>(new Set());

  // Излизане без готов детайл: задачата на сървъра се изтрива (иначе би останала като недовършено сканиране).
  useEffect(
    () => () => {
      if (!finished.current && jobRef.current && !editId) cancelJob(jobRef.current).catch(() => {});
      if (folder.exists) folder.delete();
    },
    [folder, editId],
  );

  // Промяна на построен детайл: описанието му от сървъра (последното построено).
  useEffect(() => {
    if (!editing?.cad || !editing.jobId) return;
    cadEdit(editing.jobId, editing.cad, { values: {} })
      .then((st) => {
        setState(st);
        setPhase('review');
      })
      .catch((e) => {
        setError(`Детайлът вече не е на сървъра: ${errorText(e)}`);
        setPhase('review');
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function ensureJob(): Promise<string> {
    if (jobRef.current) return jobRef.current;
    const id = (await retrying(() => createJob())).id;
    jobRef.current = id;
    setJobId(id);
    return id;
  }

  // Всяка снимка се качва веднага, една след друга, и сървърът започва да я чете, докато се снима следващата.
  function upload(photo: CadPhoto, file: File) {
    setUploading((n) => n + 1);
    queue.current = queue.current
      .then(async () => {
        const id = await ensureJob();
        await uploadPhoto(id, file);
        failed.current.delete(photo);
        cadPrepare(id).catch(() => {}); // само за да е по-бързо накрая; грешките се виждат при четенето
      })
      .catch(() => {
        failed.current.add(photo);
      })
      .finally(() => setUploading((n) => n - 1));
  }

  async function read() {
    setError(null);
    setPhase('reading');
    try {
      await queue.current;
      const id = await ensureJob();
      for (const photo of [...failed.current]) {
        const file = photos[photo];
        if (file) await uploadPhoto(id, file); // повторен опит за неуспешно качените
        failed.current.delete(photo);
      }
      const p = await cadRead(id, flat);
      setPlan(p);
      setOi(0);
      setPhase('outlines');
    } catch (e) {
      setError(errorText(e));
      setPhase('photos');
    }
  }

  // Готовият пример: снимките вече са на сървъра, остава само да се прочетат. После всичко е като с истински детайл.
  async function tryExample() {
    setError(null);
    setBusy(true);
    try {
      const got = await cadExample();
      jobRef.current = got.job.id;
      setJobId(got.job.id);
      setExample(got);
      setPhase('reading');
      setPlan(await cadRead(got.job.id));
      setOi(0);
      setPhase('outlines');
    } catch (e) {
      leaveExample();
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  function leaveExample() {
    if (jobRef.current) cancelJob(jobRef.current).catch(() => {});
    jobRef.current = null;
    setJobId(null);
    setExample(null);
    setPlan(null);
    setState(null);
    setSizes({});
    setAnswers({});
    setPhase('intro');
  }

  // След поправени очертания: снимките се четат наново (общите размери и линиите върху тях зависят от тях).
  async function reread() {
    if (!jobId) return;
    setError(null);
    setPlan(null);
    setPhase('reading');
    try {
      const p = await cadRead(jobId, flat);
      setPlan(p);
      setOi(0);
      setPhase('overall');
    } catch (e) {
      if (example) leaveExample();
      else setPhase('photos');
      setError(errorText(e));
    }
  }

  function retake(p: CadPhoto) {
    setShot(SHOTS.findIndex((x) => x.photo === p));
    setSingle(true);
    setError(null);
    setPhase('shoot');
  }

  async function assemble(values: Partial<Record<CadOverallId, number>>) {
    if (!jobId) return;
    setBusy(true);
    setError(null);
    setPhase('reading');
    try {
      const st = await cadAssemble(jobId, values, flat);
      setState(st);
      setPhase('review');
    } catch (e) {
      setError(errorText(e));
      // Мярка, която не пасва на снимката (сървърът казва коя): обратно на нея, не на последната.
      const w = plan?.overall.findIndex((q) => q.id === 'W') ?? -1;
      if (errorText(e).startsWith('Ширината') && w >= 0) setOi(w);
      setPhase('overall');
    } finally {
      setBusy(false);
    }
  }

  async function apply(op: CadOp) {
    if (!state || !jobId) return;
    setBusy(true);
    setError(null);
    try {
      setState(await cadEdit(jobId, state.design, op));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  function startMeasuring() {
    if (!state) return;
    const list = state.questions.filter((q) => (editing ? true : q.src !== 'measured'));
    if (!list.length) return build({});
    setAsked(list);
    // Вече въведените (връщане към прегледа и обратно) остават; при промяна на детайл: досегашните стойности.
    setAnswers((prev) =>
      Object.fromEntries(
        list.filter((q) => q.id in prev || editing).map((q) => [q.id, q.id in prev ? prev[q.id] : q.value]),
      ),
    );
    setQi(0);
    setPhase(list[0].main === false ? 'more' : 'measure');
  }

  async function build(values: Record<string, number | null>) {
    if (!state || !jobId) return;
    setBusy(true);
    setError(null);
    try {
      const measured = await cadEdit(jobId, state.design, { values });
      setState(measured);
      const job = await cadBuild(jobId, measured.design);
      const report = job.report!;
      finished.current = true;
      const size = report.cad?.size_mm.map(mmText).join(' × ');
      if (editing) {
        for (const local of [modelFile(editing.id), modelFile(editing.id, true)]) if (local.exists) local.delete(); // новият се изтегля наново
        updateScan(editing.id, {
          report,
          longestMm: report.real_mm ?? undefined,
          cad: measured.design,
          status: 'done',
        });
        router.back();
        return;
      }
      const scan = createScan(currentUserId() ?? undefined, 'cad');
      updateScan(scan.id, {
        status: 'done',
        jobId,
        report,
        longestMm: report.real_mm ?? undefined,
        cad: measured.design,
        title: `${example ? `Пример: ${example.name}` : 'CAD детайл'} ${size ?? ''} мм`.trim(),
      });
      router.replace({ pathname: '/viewer/[id]', params: { id: scan.id } });
    } catch (e) {
      setError(errorText(e));
      setPhase((p) => (p === 'building' ? 'measure' : p));
    } finally {
      setBusy(false);
    }
  }

  function answer(value: number | null) {
    const q = asked[qi];
    const next = { ...answers, [q.id]: value };
    setAnswers(next);
    if (qi === main - 1 && asked.length > main) return setPhase('more');
    if (qi < asked.length - 1) {
      setQi(qi + 1);
      return;
    }
    build(next);
  }

  // Колко е общият размер по снимката, от вече измерения (ширината от дължината): ключ 54 x 24 мм, въведен като
  // 54 x 54, ставаше квадратна плоча. Сега се вижда под въпроса, а голямо разминаване се потвърждава.
  function photoGuess(q: CadOverall): number | null {
    const known = q.guess ? sizes[q.guess.of] : undefined;
    return q.guess && known ? Math.round(q.guess.k * known * 10) / 10 : null;
  }

  function answerOverall(value: number | null) {
    if (!plan || value == null) return;
    const q = plan.overall[oi];
    const guess = photoGuess(q);
    if (guess && Math.abs(Math.log(value / guess)) > Math.log(GUESS_ASK)) {
      showDialog(
        'Проверете мярката',
        `По снимката ${q.name.toLowerCase()} е около ${mmText(guess)} мм, а въведохте ${mmText(value)} мм. Ако сте измерили друга страна, моделът няма да прилича на предмета.`,
        [
          { text: 'Ще измеря отново', style: 'cancel' },
          { text: `Вярно е: ${mmText(value)} мм`, onPress: () => takeOverall(q.id, value) },
        ],
      );
      return;
    }
    takeOverall(q.id, value);
  }

  function takeOverall(id: CadOverallId, value: number) {
    if (!plan) return;
    const next = { ...sizes, [id]: value };
    setSizes(next);
    if (oi < plan.overall.length - 1) {
      setOi(oi + 1);
      return;
    }
    assemble(next);
  }

  // --- Екраните ---

  if (phase === 'shoot') {
    if (!permission) return <View style={s.black} />;
    if (!permission.granted)
      return (
        <Screen>
          <Header title="Достъп до камерата" />
          {permission.canAskAgain ? (
            <Button title="Разреши камерата" icon="camera-outline" onPress={requestPermission} />
          ) : (
            <Small>Достъпът до камерата е отказан. Разрешете го от настройките на телефона.</Small>
          )}
          <Button title="Назад" variant="ghost" onPress={() => setPhase('intro')} />
        </Screen>
      );
    const photo = SHOTS[shot].photo;
    const step = order.indexOf(photo);
    const done = (file: File | null) => {
      if (file) {
        setPhotos((p) => ({ ...p, [photo]: file }));
        upload(photo, file);
      }
      if (single || step < 0 || step === order.length - 1) {
        setSingle(false);
        setPhase('photos');
      } else setShot(SHOTS.findIndex((x) => x.photo === order[step + 1]));
    };
    const close = () => {
      if (!single) return router.back();
      setSingle(false);
      setPhase('photos');
    };
    return (
      <Shoot
        key={`${shot}-${single}`}
        index={shot}
        step={step + 1}
        count={order.length}
        only={single}
        folder={folder}
        onTaken={done}
        onSkip={() => done(null)}
        onClose={close}
      />
    );
  }

  if (phase === 'photos')
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Photos
          shots={order}
          photos={photos}
          uploading={uploading > 0}
          error={error}
          onRetake={retake}
          onNext={read}
          onBack={() => setPhase('intro')}
        />
      </SafeAreaView>
    );

  if (phase === 'reading' || phase === 'building')
    return (
      <SafeAreaView style={s.safe}>
        <View style={s.wait}>
          <ActivityIndicator size="large" />
          <Text style={s.waitTitle}>
            {phase === 'building' ? 'Строя модела…' : editing ? 'Зареждане на детайла…' : plan ? 'Сглобявам формата…' : 'Чета снимките…'}
          </Text>
          <Small>
            {phase === 'building'
              ? 'Само от вашите мерки. Няколко секунди.'
              : plan
                ? 'Очертания, стъпала и отвори от всички снимки. Няколко секунди.'
                : 'Намирам предмета на всяка снимка. До половин минута.'}
          </Small>
        </View>
      </SafeAreaView>
    );

  if (phase === 'outlines' && plan && jobId)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Outlines
          jobId={jobId}
          photos={plan.photos}
          error={error}
          onNext={(changed) => (changed ? reread() : setPhase('overall'))}
          onBack={example ? leaveExample : () => setPhase('photos')}
          onRetake={example ? undefined : retake}
        />
      </SafeAreaView>
    );

  if (phase === 'overall' && plan && jobId && plan.overall[oi]) {
    const q = plan.overall[oi];
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Measure
          key={q.id}
          jobId={jobId}
          stamp={plan.stamp}
          kicker="Общите размери ·"
          zero={false}
          question={{
            ...q,
            hint: photoGuess(q) ? `${q.hint} По снимката: около ${mmText(photoGuess(q)!)} мм.` : q.hint,
            est: null,
            value: sizes[q.id] ?? null,
            src: 'photo',
            optional: false,
            kind: q.id === 'D' ? 'diameter' : 'length',
          }}
          index={oi}
          count={plan.overall.length}
          example={!!example}
          answer={sizes[q.id] ?? example?.sizes[q.id]}
          busy={busy}
          error={error ?? (oi === 0 && plan.warnings.length ? plan.warnings.join(' ') : null)}
          onAnswer={answerOverall}
          onBack={() => (oi > 0 ? setOi(oi - 1) : setPhase('outlines'))}
        />
      </SafeAreaView>
    );
  }

  if (phase === 'review' && state && jobId)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Review
          jobId={jobId}
          state={state}
          busy={busy}
          error={error}
          onOp={apply}
          onNext={startMeasuring}
          onRetake={
            editing || example
              ? undefined
              : () => {
                  setError(null);
                  setPhase('photos');
                }
          }
        />
      </SafeAreaView>
    );

  if (phase === 'measure' && state && jobId && asked[qi])
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Measure
          key={asked[qi].id}
          jobId={jobId}
          stamp={state.stamp}
          question={asked[qi]}
          kicker={qi < main ? 'Инженерен CAD · мярка' : 'По желание · мярка'}
          index={qi < main ? qi : qi - main}
          count={qi < main ? main : asked.length - main}
          final={qi === asked.length - 1}
          example={!!example}
          hole={!!state?.design.features.some((f) => f.t === 'hole' && !f.keep && f.d === asked[qi].id)}
          answer={answers[asked[qi].id] ?? (example ? asked[qi].est : undefined)}
          busy={busy}
          error={error}
          onAnswer={answer}
          onBuild={qi < main ? undefined : () => build(answers)}
          onBack={() => (qi === main ? setPhase('more') : qi > 0 ? setQi(qi - 1) : setPhase('review'))}
        />
      </SafeAreaView>
    );

  if (phase === 'more')
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Screen>
          <Header
            kicker="Инженерен CAD · мерките"
            title={main ? 'Главните мерки са готови' : 'Формата е готова'}
            sub={`Остават още ${asked.length - main} по-малки. Каквото не измерите, моделът взема от снимките и го отбелязва като оценка; можете да го измерите и по-късно.`}
          />
          {error && <ErrorText>{error}</ErrorText>}
          <Button title="Построй модела" variant="brand" size="lg" icon="cube-outline" loading={busy} onPress={() => build(answers)} />
          <Button
            title={`Уточни още ${asked.length - main}`}
            sub="малките стъпала, отвори и заобляния"
            variant="secondary"
            size="lg"
            icon="options-outline"
            disabled={busy}
            onPress={() => {
              setQi(main);
              setPhase('measure');
            }}
          />
          <Button
            title="Назад"
            variant="ghost"
            icon="arrow-back"
            disabled={busy}
            onPress={() => (main ? (setQi(main - 1), setPhase('measure')) : setPhase('review'))}
          />
        </Screen>
      </SafeAreaView>
    );

  if (phase === 'review' && error)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Screen>
          <Header title="Детайлът не се зареди" />
          <ErrorText>{error}</ErrorText>
          <Button title="Назад" variant="secondary" onPress={() => router.back()} />
        </Screen>
      </SafeAreaView>
    );

  const started = Object.keys(photos).length > 0;
  return (
    <SafeAreaView style={s.safe} edges={['top']}>
      <Screen>
        <Header
          kicker={CAD_INFO.label}
          title="Детайл 1:1 от снимки и мерки"
          sub="Снимките казват каква е формата, вашите мерки казват колко е голяма. Моделът е само от вашите числа."
        />
        <Section label="Как става">
          <Card style={s.card}>
            {STEPS.map(([title, text], k) => (
              <View key={title} style={s.step}>
                <Text style={s.stepNum}>{k + 1}</Text>
                <View style={s.flex}>
                  <Text style={s.label}>{title}</Text>
                  <Small>{text}</Small>
                </View>
              </View>
            ))}
          </Card>
        </Section>
        {started ? (
          <Button title="Към снимките" variant="brand" size="lg" icon="camera-outline" onPress={() => setPhase('photos')} />
        ) : (
          <>
            <Button
              title="Обемен предмет"
              sub="Снимки от всички страни (до 6): кутия, флашка, капачка, вал"
              variant="brand"
              size="lg"
              icon="cube-outline"
              onPress={() => {
                setFlat(false);
                setShot(0);
                setPhase('shoot');
              }}
            />
            <Button
              title="Плосък детайл"
              sub="Само отгоре и отдолу: кука, пластина, шайба, уплътнение. Една дебелина навсякъде"
              variant="secondary"
              size="lg"
              icon="layers-outline"
              onPress={() => {
                setFlat(true);
                setShot(0);
                setPhase('shoot');
              }}
            />
            <Button
              title="Пробвай с готов пример"
              sub="Без детайл и без снимане: скоба за мотор с шест готови снимки. Нарисувана е на компютър"
              variant="secondary"
              size="lg"
              icon="sparkles-outline"
              loading={busy}
              onPress={tryExample}
            />
            {error && <ErrorText>{error}</ErrorText>}
          </>
        )}
        <Button title="Назад" variant="ghost" onPress={() => router.back()} />
      </Screen>
    </SafeAreaView>
  );
}

const STEPS: [string, string][] = [
  [
    'Снимки от всички страни',
    'До 6 снимки отгоре: за всяка обръщате предмета с друга страна нагоре. Картинка показва коя и как; нивелирът казва кога телефонът е прав. Плосък детайл: само отгоре и отдолу.',
  ],
  ['Общите размери', 'Дължина, ширина, височина: оранжева линия върху вашата снимка показва какво да измерите.'],
  ['Какво виждам', 'Сървърът разчита очертанията, стъпалата и отворите; проверявате ги в 3D и добавяте пропуснатото.'],
  ['Мерките, по една', 'Първо главните, всяка с линия върху снимката. Малките са по желание: остават с оценката от снимките.'],
  ['CAD файловете', 'STEP за SolidWorks, Fusion, FreeCAD, Onshape; кодът на модела; STL; чертеж.'],
];

const useStyles = makeStyles((c) => ({
  safe: { flex: 1, backgroundColor: c.bg },
  black: { flex: 1, backgroundColor: palettes.dark.bg }, // зад камерата: винаги тъмно
  flex: { flex: 1 },
  card: { gap: space.lg },
  label: { fontFamily: font.medium, fontSize: 15, color: c.text },
  step: { flexDirection: 'row', gap: space.md, alignItems: 'flex-start' },
  stepNum: {
    width: 22,
    color: c.accent,
    fontFamily: font.monoMedium,
    fontSize: 15,
  },
  wait: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    gap: space.md,
    padding: space.xl,
  },
  waitTitle: { color: c.text, fontFamily: font.semibold, fontSize: 18 },
}));
