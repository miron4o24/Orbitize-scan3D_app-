import { useCameraPermissions } from 'expo-camera';
import { Directory, Paths, type File } from 'expo-file-system';
import { useKeepAwake } from 'expo-keep-awake';
import { router } from 'expo-router';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, KeyboardAvoidingView, Platform, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Measure, mmText } from '@/components/cad/Measure';
import { Outlines } from '@/components/cad/Outlines';
import { Shoot } from '@/components/cad/Shoot';
import { Button, Card, ErrorText, Field, Header, Screen, Small } from '@/components/ui';
import { boxBuild, cadRead, cancelJob, createJob, errorText, retrying, uploadPhoto, type CadOverall, type CadOverallId, type CadPlan } from '@/lib/api';
import { showDialog } from '@/lib/dialog';
import { BOX_INFO } from '@/lib/prefs';
import { createScan, updateScan } from '@/lib/scans';
import { currentUserId } from '@/lib/session';
import { font, makeStyles, palettes, space } from '@/theme';

// Кутия за предмет (сървър app/box.py): една снимка отгоре, проверка на очертанието (поправка с докосване, като в
// инженерния режим) и мерките на предмета. Сървърът прави основа с гнездо във формата на предмета, с два полукръгли
// изреза за пръстите, и капак, по желание с гравиран надпис; резултатът е обикновен модел (STL, AR, линк).

type Phase = 'intro' | 'shoot' | 'reading' | 'outlines' | 'overall' | 'label' | 'building';

const TEXT_MAX = 30; // знака, като TEXT_MAX в app/box.py
const GUESS_ASK = 1.1; // като в инженерния режим: мярка, различна от снимката с повече от 10%, се потвърждава

// Височината на предмета, както лежи в кутията (сървърът пита "дебелина" за плосък детайл).
const HEIGHT: Partial<CadOverall> = {
  name: 'Височина',
  ask: 'Измерете височината на предмета, както лежи на масата.',
  hint: 'От масата до най-високата му точка. Гнездото става с половин милиметър по-дълбоко.',
};

export default function BoxMaker() {
  useKeepAwake();
  const s = useStyles();
  const [permission, requestPermission] = useCameraPermissions();
  const [folder] = useState(() => {
    const d = new Directory(Paths.cache, `box-${Date.now().toString(36)}`);
    d.create({ intermediates: true, idempotent: true });
    return d;
  });
  const [phase, setPhase] = useState<Phase>('intro');
  const [jobId, setJobId] = useState<string | null>(null);
  const [plan, setPlan] = useState<CadPlan | null>(null);
  const [oi, setOi] = useState(0);
  const [sizes, setSizes] = useState<Partial<Record<CadOverallId, number>>>({});
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const jobRef = useRef<string | null>(null);
  const finished = useRef(false);

  // Излизане без кутия: задачата на сървъра се изтрива.
  useEffect(
    () => () => {
      if (!finished.current && jobRef.current) cancelJob(jobRef.current).catch(() => {});
      if (folder.exists) folder.delete();
    },
    [folder],
  );

  async function read(file: File) {
    setError(null);
    setPhase('reading');
    try {
      const id = jobRef.current ?? (await retrying(() => createJob())).id;
      jobRef.current = id;
      setJobId(id);
      await uploadPhoto(id, file);
      setPlan(await cadRead(id, true));
      setSizes({});
      setOi(0);
      setPhase('outlines');
    } catch (e) {
      setError(errorText(e));
      setPhase('intro');
    }
  }

  // След поправено очертание: снимката се чете наново (оценките на размерите зависят от него).
  async function reread() {
    if (!jobId) return;
    setError(null);
    setPhase('reading');
    try {
      setPlan(await cadRead(jobId, true));
      setOi(0);
      setPhase('overall');
    } catch (e) {
      setError(errorText(e));
      setPhase('outlines');
    }
  }

  function photoGuess(q: CadOverall): number | null {
    const known = q.guess ? sizes[q.guess.of] : undefined;
    return q.guess && known ? Math.round(q.guess.k * known * 10) / 10 : null;
  }

  function answer(value: number | null) {
    if (!plan || value == null) return;
    const q = plan.overall[oi];
    const guess = photoGuess(q);
    if (guess && Math.abs(Math.log(value / guess)) > Math.log(GUESS_ASK)) {
      showDialog(
        'Проверете мярката',
        `По снимката ${q.name.toLowerCase()} е около ${mmText(guess)} мм, а въведохте ${mmText(value)} мм. Ако сте измерили друга страна, гнездото няма да пасне на предмета.`,
        [
          { text: 'Ще измеря отново', style: 'cancel' },
          { text: `Вярно е: ${mmText(value)} мм`, onPress: () => take(q.id, value) },
        ],
      );
      return;
    }
    take(q.id, value);
  }

  function take(id: CadOverallId, value: number) {
    if (!plan) return;
    const next = { ...sizes, [id]: value };
    setSizes(next);
    if (oi < plan.overall.length - 1) setOi(oi + 1);
    else setPhase('label');
  }

  async function build(v: Partial<Record<CadOverallId, number>>) {
    if (!jobId) return;
    // Кръгъл отгоре (капачка, чаша): диаметърът е и дължината, и ширината.
    const L = v.L ?? v.D;
    const W = v.W ?? v.D;
    if (!L || !W || !v.H) return;
    setBusy(true);
    setError(null);
    setPhase('building');
    try {
      const job = await boxBuild(jobId, { L, W, H: v.H, text: text.trim() });
      const report = job.report!;
      finished.current = true;
      const item = report.box?.item_mm.map(mmText).join(' × ');
      const scan = createScan(currentUserId() ?? undefined, 'box');
      updateScan(scan.id, {
        status: 'done',
        jobId,
        report,
        longestMm: report.real_mm ?? undefined,
        title: `Кутия за ${item ?? ''} мм`.trim(),
      });
      router.replace({ pathname: '/viewer/[id]', params: { id: scan.id } });
    } catch (e) {
      setError(errorText(e));
      setPhase('label');
    } finally {
      setBusy(false);
    }
  }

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
    return (
      <Shoot
        index={0}
        step={1}
        count={1}
        only
        folder={folder}
        onTaken={read}
        onSkip={() => setPhase('intro')}
        onClose={() => setPhase('intro')}
      />
    );
  }

  if (phase === 'reading' || phase === 'building')
    return (
      <SafeAreaView style={s.safe}>
        <View style={s.wait}>
          <ActivityIndicator size="large" />
          <Text style={s.waitTitle}>{phase === 'building' ? 'Строя кутията…' : 'Чета снимката…'}</Text>
          <Small>{phase === 'building' ? 'Гнездото по формата на предмета, изрезите и капака. Няколко секунди.' : 'Намирам предмета. До половин минута.'}</Small>
        </View>
      </SafeAreaView>
    );

  if (phase === 'outlines' && plan && jobId)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Outlines
          jobId={jobId}
          photos={['top']}
          error={error}
          onNext={(changed) => (changed ? reread() : setPhase('overall'))}
          onBack={() => setPhase('intro')}
          onRetake={() => setPhase('shoot')}
        />
      </SafeAreaView>
    );

  if (phase === 'overall' && plan && jobId && plan.overall[oi]) {
    const base = plan.overall[oi];
    const q = base.id === 'H' ? { ...base, ...HEIGHT } : base;
    const guess = photoGuess(q);
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Measure
          key={q.id}
          jobId={jobId}
          stamp={plan.stamp}
          kicker="Мерките на предмета ·"
          zero={false}
          question={{
            ...q,
            hint: guess ? `${q.hint} По снимката: около ${mmText(guess)} мм.` : q.hint,
            est: null,
            value: sizes[q.id] ?? null,
            src: 'photo',
            optional: false,
            kind: q.id === 'D' ? 'diameter' : 'length',
          }}
          index={oi}
          count={plan.overall.length}
          answer={sizes[q.id]}
          busy={busy}
          error={error}
          onAnswer={answer}
          onBack={() => (oi > 0 ? setOi(oi - 1) : setPhase('outlines'))}
        />
      </SafeAreaView>
    );
  }

  if (phase === 'label' && plan && jobId)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <KeyboardAvoidingView style={s.flex} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
          <Screen>
            <Header kicker="Кутия · по желание" title="Надпис на капака" sub="Гравира се в горната страна на капака." />
            <Field
              value={text}
              onChangeText={setText}
              placeholder="напр. Винтове M3"
              maxLength={TEXT_MAX}
              autoCapitalize="sentences"
              returnKeyType="done"
              onSubmitEditing={() => build(sizes)}
            />
            <Small>
              Буквите са вдлъбнати, за да се печата капакът без подпори. В прегледа са отдолу на капака и огледални, защото той се печата
              обърнат. Колкото по-кратък е надписът, толкова по-големи са буквите.
            </Small>
            {error && <ErrorText>{error}</ErrorText>}
            <Button
              title={text.trim() ? 'Направи кутията с надписа' : 'Направи кутията без надпис'}
              variant="brand"
              size="lg"
              icon="cube-outline"
              onPress={() => build(sizes)}
            />
            <Button
              title="Назад"
              variant="ghost"
              onPress={() => {
                setError(null);
                setPhase('overall');
              }}
            />
          </Screen>
        </KeyboardAvoidingView>
      </SafeAreaView>
    );

  return (
    <SafeAreaView style={s.safe} edges={['top']}>
      <Screen>
        <Header title="Кутия за предмет" sub={`Една снимка отгоре и три мерки · ${BOX_INFO.time}`} />
        <Card style={s.card}>
          {STEPS.map(([title, text], i) => (
            <View key={title} style={s.step}>
              <Text style={s.stepNum}>{i + 1}</Text>
              <View style={s.flex}>
                <Text style={s.label}>{title}</Text>
                <Small>{text}</Small>
              </View>
            </View>
          ))}
        </Card>
        {error && <ErrorText>{error}</ErrorText>}
        <Button title="Снимай отгоре" variant="brand" size="lg" icon="camera-outline" onPress={() => setPhase('shoot')} />
        <Button title="Назад" variant="ghost" onPress={() => router.back()} />
      </Screen>
    </SafeAreaView>
  );
}

const STEPS: [string, string][] = [
  ['Снимка отгоре', 'Предметът на масата, както ще лежи в кутията. Телефонът успореден на масата: нивелирът казва кога.'],
  ['Очертанието', 'Проверявате дали линията следва предмета. Докосване поправя грешно изрязване.'],
  ['Три мерки', 'Дължина, ширина и височина на предмета, с линийка или шублер.'],
  [
    'Кутията',
    'Гнездо във формата на предмета с 1 мм хлабина, два полукръгли изреза за пръстите, за да се вади лесно, и капак, по желание с надпис. Двете части се печатат без подпори.',
  ],
];

const useStyles = makeStyles((c) => ({
  safe: { flex: 1, backgroundColor: c.bg },
  black: { flex: 1, backgroundColor: palettes.dark.bg },
  flex: { flex: 1 },
  card: { gap: space.lg },
  label: { fontFamily: font.medium, fontSize: 15, color: c.text },
  step: { flexDirection: 'row', gap: space.md, alignItems: 'flex-start' },
  stepNum: { width: 22, color: c.accent, fontFamily: font.monoMedium, fontSize: 15 },
  wait: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: space.md, padding: space.xl },
  waitTitle: { color: c.text, fontFamily: font.semibold, fontSize: 18 },
}));
