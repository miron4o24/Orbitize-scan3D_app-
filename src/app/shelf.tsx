import { useCameraPermissions } from 'expo-camera';
import { Directory, Paths, type File } from 'expo-file-system';
import { Image } from 'expo-image';
import { useKeepAwake } from 'expo-keep-awake';
import { router } from 'expo-router';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, KeyboardAvoidingView, Platform, Text, View, useWindowDimensions } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { mmOf, mmText } from '@/components/cad/Measure';
import { Shoot } from '@/components/cad/Shoot';
import { ZoomTap } from '@/components/cad/ZoomTap';
import { Arrange } from '@/components/shelf/Arrange';
import { Button, Card, ErrorText, Field, Header, Screen, Small } from '@/components/ui';
import {
  authHeaders,
  cancelJob,
  createJob,
  errorText,
  retrying,
  shelfBuild,
  shelfCheck,
  shelfLayout,
  shelfOutlineUrl,
  shelfRead,
  shelfTap,
  shelfToolUrl,
  uploadPhoto,
  type ShelfFound,
  type ShelfLayout,
  type ShelfSizes,
  type ShelfSpot,
} from '@/lib/api';
import { SHELF_INFO } from '@/lib/prefs';
import { createScan, updateScan } from '@/lib/scans';
import { currentUserId } from '@/lib/session';
import { font, makeStyles, palettes, radius, space, useColors } from '@/theme';

// Поставка за рафт (сървър app/shelf.py): една снимка отгоре на всички инструменти, проверка на очертанията (докосване
// маха или добавя инструмент), мерките на рафта, на всеки инструмент дебелината (и дължината и ширината, ако под тях
// няма лист на квадратчета), подредбата (потребителят мести и върти инструментите) и поставката с гнездо за всеки,
// с два полукръгли изреза за пръстите като в кутията. Резултатът е обикновен модел (STL, печат на части, AR, линк).

type Phase = 'intro' | 'shoot' | 'reading' | 'tools' | 'shelf' | 'tool' | 'arrange' | 'building';
type Entry = { L: string; W: string; H: string; own: boolean }; // own: размерите въведени, а не от квадратчетата

const TOOL_MIN = 3; // мм, като MIN_TOOL и MAX_TOOL в app/shelf.py
const DEPTH_MIN = 0.5;
const DEPTH_MAX = 150;
const SHELF_MIN = 20;
const TURN = 45; // градуса при всяко "Завърти"

const empty: Entry = { L: '', W: '', H: '', own: false };

export default function ShelfMaker() {
  useKeepAwake();
  const s = useStyles();
  const c = useColors();
  const { height } = useWindowDimensions();
  const [permission, requestPermission] = useCameraPermissions();
  const [folder] = useState(() => {
    const d = new Directory(Paths.cache, `shelf-${Date.now().toString(36)}`);
    d.create({ intermediates: true, idempotent: true });
    return d;
  });
  const [phase, setPhase] = useState<Phase>('intro');
  const [jobId, setJobId] = useState<string | null>(null);
  const [found, setFound] = useState<ShelfFound | null>(null);
  const [stamp, setStamp] = useState('0');
  const [ratio, setRatio] = useState(4 / 3);
  const [shelf, setShelf] = useState({ L: '', W: '' });
  const [entries, setEntries] = useState<Entry[]>([]);
  const [ti, setTi] = useState(0);
  const [layout, setLayout] = useState<ShelfLayout | null>(null);
  const [spots, setSpots] = useState<ShelfSpot[]>([]);
  const [bad, setBad] = useState<number[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const jobRef = useRef<string | null>(null);
  const finished = useRef(false);
  const checking = useRef(0);
  const spotsRef = useRef<ShelfSpot[]>([]); // подредбата веднага след всяко преместване (за проверката при пускане)

  // Излизане без поставка: задачата на сървъра се изтрива.
  useEffect(
    () => () => {
      if (!finished.current && jobRef.current) cancelJob(jobRef.current).catch(() => {});
      if (folder.exists) folder.delete();
    },
    [folder],
  );

  function take(next: ShelfFound) {
    setFound(next);
    setStamp(String(Date.now()));
    // Номерата се сменят при поправка: въведеното досега важи само ако броят е същият.
    setEntries((old) => (old.length === next.tools.length ? old : next.tools.map(() => ({ ...empty }))));
    setLayout(null);
  }

  async function read(file: File) {
    setError(null);
    setPhase('reading');
    try {
      const id = jobRef.current ?? (await retrying(() => createJob())).id;
      jobRef.current = id;
      setJobId(id);
      await uploadPhoto(id, file);
      take(await shelfRead(id));
      setPhase('tools');
    } catch (e) {
      setError(errorText(e));
      setPhase('intro');
    }
  }

  async function tap(x: number, y: number) {
    if (!jobId || busy) return;
    setBusy(true);
    setError(null);
    try {
      take(await shelfTap(jobId, x, y));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  const shelfL = mmOf(shelf.L);
  const shelfW = mmOf(shelf.W);
  const shelfOk = !!shelfL && !!shelfW && shelfL >= SHELF_MIN && shelfW >= SHELF_MIN;

  function sizesOf(list: Entry[]): ShelfSizes[] {
    return list.map((e, i) => {
      const H = mmOf(e.H) ?? 0;
      const measured = found?.grid && !e.own ? found.tools[i] : undefined;
      if (measured) return { H };
      return { L: mmOf(e.L), W: mmOf(e.W), H };
    });
  }

  function entryOk(e: Entry, i: number) {
    const H = mmOf(e.H);
    if (!H || H < DEPTH_MIN || H > DEPTH_MAX) return false;
    if (found?.grid && !e.own && found.tools[i]?.L) return true;
    const L = mmOf(e.L);
    const W = mmOf(e.W);
    return !!L && !!W && L >= TOOL_MIN && W >= TOOL_MIN;
  }

  function edit(patch: Partial<Entry>) {
    setEntries((old) => old.map((e, i) => (i === ti ? { ...e, ...patch } : e)));
  }

  async function arrange() {
    if (!jobId || !shelfL || !shelfW) return;
    setBusy(true);
    setError(null);
    try {
      const got = await shelfLayout(jobId, shelfL, shelfW, sizesOf(entries));
      setLayout(got);
      spotsRef.current = got.tools.map(({ turn, x, y }) => ({ turn, x, y }));
      setSpots(spotsRef.current);
      setBad([]);
      setSelected(null);
      setPhase('arrange');
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  async function check(next: ShelfSpot[]) {
    if (!jobId || !shelfL || !shelfW) return;
    const n = ++checking.current;
    try {
      const got = await shelfCheck(jobId, shelfL, shelfW, sizesOf(entries), next);
      if (n === checking.current) setBad(got.bad); // само отговорът за последното преместване
    } catch (e) {
      if (n === checking.current) setError(errorText(e));
    }
  }

  function turn() {
    if (selected == null) return;
    const next = spotsRef.current.map((p, i) => (i === selected ? { ...p, turn: (p.turn + TURN) % 360 } : p));
    spotsRef.current = next;
    setSpots(next);
    void check(next);
  }

  async function build() {
    if (!jobId || !shelfL || !shelfW) return;
    setBusy(true);
    setError(null);
    setPhase('building');
    try {
      const job = await shelfBuild(jobId, shelfL, shelfW, sizesOf(entries), spots);
      const report = job.report!;
      finished.current = true;
      const size = report.shelf?.size_mm.slice(0, 2).map(mmText).join(' × ');
      const scan = createScan(currentUserId() ?? undefined, 'shelf');
      updateScan(scan.id, {
        status: 'done',
        jobId,
        report,
        longestMm: report.real_mm ?? undefined,
        title: `Поставка ${size ?? ''} мм`.trim(),
      });
      router.replace({ pathname: '/viewer/[id]', params: { id: scan.id } });
    } catch (e) {
      setError(errorText(e));
      setPhase('arrange');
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
    return <Shoot index={0} step={1} count={1} only folder={folder} onTaken={read} onSkip={() => setPhase('intro')} onClose={() => setPhase('intro')} />;
  }

  if (phase === 'reading' || phase === 'building')
    return (
      <SafeAreaView style={s.safe}>
        <View style={s.wait}>
          <ActivityIndicator size="large" />
          <Text style={s.waitTitle}>{phase === 'building' ? 'Строя поставката…' : 'Търся инструментите…'}</Text>
          <Small>
            {phase === 'building'
              ? 'Гнездата по формата на инструментите, с изрезите за пръстите. Няколко секунди.'
              : 'Изрязвам всеки инструмент и меря квадратчетата, ако има. До половин минута.'}
          </Small>
        </View>
      </SafeAreaView>
    );

  if (phase === 'tools' && found && jobId)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <Screen>
          <Header
            kicker="Поставка · проверка"
            title={`Инструменти: ${found.tools.length}`}
            sub="Всеки има номер и оранжева линия. Докоснете линия, която не е инструмент (сянка, лист), за да я махнете. Докоснете пропуснат инструмент или част от него (тънкото жило на отвертка), за да го добавите."
          />
          <View>
            <ZoomTap ratio={ratio} disabled={busy} onTap={tap} label="Снимката: докоснете инструмент или линия">
              <Image
                source={{ uri: shelfOutlineUrl(jobId, stamp), headers: authHeaders() }}
                style={s.fill}
                contentFit="fill"
                transition={120}
                onLoad={(e) => e.source.width && e.source.height && setRatio(e.source.width / e.source.height)}
              />
            </ZoomTap>
            {busy && (
              <View style={s.busy}>
                <ActivityIndicator color={c.accent} size="large" />
              </View>
            )}
          </View>
          <Small>
            {found.grid
              ? 'Под инструментите има лист на квадратчета: размерите им са от него. Ще ви питам само дебелината на всеки.'
              : 'Няма лист на квадратчета (10 мм): ще ви питам дължината, ширината и дебелината на всеки инструмент.'}
          </Small>
          {error && <ErrorText>{error}</ErrorText>}
          <Button
            title="Всички са точни: напред"
            variant="brand"
            size="lg"
            icon="arrow-forward"
            disabled={busy || !found.tools.length}
            onPress={() => {
              setError(null);
              setPhase('shelf');
            }}
          />
          <Button title="Снимай отново" variant="ghost" icon="camera-outline" disabled={busy} onPress={() => setPhase('shoot')} />
        </Screen>
      </SafeAreaView>
    );

  if (phase === 'shelf' && found)
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <KeyboardAvoidingView style={s.flex} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
          <Screen>
            <Header kicker="Поставка · рафтът" title="Мерките на рафта" sub="Отвътре, от стена до стена. Поставката излиза с 1 мм по-малка, за да влиза." />
            <Text style={s.label}>Дължина (отпред, отляво надясно)</Text>
            <Field value={shelf.L} onChangeText={(L) => setShelf((v) => ({ ...v, L }))} placeholder="мм" keyboardType="decimal-pad" />
            <Text style={s.label}>Дълбочина (отпред назад)</Text>
            <Field value={shelf.W} onChangeText={(W) => setShelf((v) => ({ ...v, W }))} placeholder="мм" keyboardType="decimal-pad" />
            <Small>Поставка, по-голяма от плочата на принтера, се печата на части (при изтеглянето за печат).</Small>
            <Button
              title="Напред"
              variant="brand"
              size="lg"
              icon="arrow-forward"
              disabled={!shelfOk}
              onPress={() => {
                setTi(0);
                setPhase('tool');
              }}
            />
            <Button title="Назад" variant="ghost" onPress={() => setPhase('tools')} />
          </Screen>
        </KeyboardAvoidingView>
      </SafeAreaView>
    );

  if (phase === 'tool' && found && jobId && entries[ti]) {
    const e = entries[ti];
    const measured = found.grid ? found.tools[ti] : undefined;
    const fromGrid = !!measured?.L && !e.own;
    const last = ti === found.tools.length - 1;
    return (
      <SafeAreaView style={s.safe} edges={['top']}>
        <KeyboardAvoidingView style={s.flex} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
          <Screen>
            <Header kicker={`Поставка · инструмент ${ti + 1} от ${found.tools.length}`} title={`Инструмент ${ti + 1}`} />
            <Image source={{ uri: shelfToolUrl(jobId, ti, stamp), headers: authHeaders() }} style={s.tool} contentFit="contain" transition={120} />
            {fromGrid && measured?.L && measured.W ? (
              <Card>
                <Text style={s.label}>
                  По квадратчетата: {mmText(measured.L)} × {mmText(measured.W)} мм
                </Text>
                <Small>Ако не е вярно (лист с друг размер на квадратчетата), въведете ги сами.</Small>
                <Button title="Ще ги въведа" variant="secondary" icon="create-outline" onPress={() => edit({ own: true })} />
              </Card>
            ) : (
              <>
                <Text style={s.label}>Дължина (най-дългата страна)</Text>
                <Field value={e.L} onChangeText={(L) => edit({ L })} placeholder="мм" keyboardType="decimal-pad" />
                <Text style={s.label}>Ширина</Text>
                <Field value={e.W} onChangeText={(W) => edit({ W })} placeholder="мм" keyboardType="decimal-pad" />
              </>
            )}
            <Text style={s.label}>Дебелина (както лежи)</Text>
            <Field value={e.H} onChangeText={(H) => edit({ H })} placeholder="мм" keyboardType="decimal-pad" />
            <Small>От масата до най-високата му точка: толкова дълбоко е гнездото, за да лежи наравно с поставката.</Small>
            {error && <ErrorText>{error}</ErrorText>}
            <Button
              title={last ? 'Подреди ги' : 'Следващ инструмент'}
              variant="brand"
              size="lg"
              icon="arrow-forward"
              loading={busy}
              disabled={!entryOk(e, ti)}
              onPress={() => (last ? arrange() : setTi(ti + 1))}
            />
            <Button
              title="Назад"
              variant="ghost"
              disabled={busy}
              onPress={() => {
                setError(null);
                if (ti > 0) setTi(ti - 1);
                else setPhase('shelf');
              }}
            />
          </Screen>
        </KeyboardAvoidingView>
      </SafeAreaView>
    );
  }

  if (phase === 'arrange' && layout)
    return (
      <SafeAreaView style={s.safe} edges={['top', 'bottom']}>
        <View style={s.arrange}>
          <Header
            kicker="Поставка · подредба"
            title="Къде е всеки инструмент"
            sub="Влачете инструментите, докоснете един и го завъртете. Червеното се застъпва с друг или стига до ръба."
          />
          <Arrange
            layout={layout}
            spots={spots}
            bad={bad}
            selected={selected}
            maxHeight={height * 0.42}
            onSelect={setSelected}
            onMove={(i, p) => {
              spotsRef.current = spotsRef.current.map((o, j) => (j === i ? p : o));
              setSpots(spotsRef.current);
            }}
            onMoved={() => void check(spotsRef.current)}
          />
          <Small>
            Поставка {mmText(layout.size[0])} × {mmText(layout.size[1])} мм
            {selected != null ? ` · избран: ${selected + 1}` : ''}
          </Small>
          {error && <ErrorText>{error}</ErrorText>}
          <View style={s.row}>
            <Button title={`Завърти ${TURN}°`} variant="secondary" icon="refresh" disabled={selected == null || busy} onPress={turn} style={s.flex} />
            <Button title="Наново" variant="secondary" icon="grid-outline" disabled={busy} onPress={arrange} style={s.flex} />
          </View>
          <Button title="Направи поставката" variant="brand" size="lg" icon="cube-outline" disabled={busy || bad.length > 0} onPress={build} />
          <Button
            title="Назад"
            variant="ghost"
            onPress={() => {
              setError(null);
              setTi(Math.max(0, entries.length - 1));
              setPhase('tool');
            }}
          />
        </View>
      </SafeAreaView>
    );

  return (
    <SafeAreaView style={s.safe} edges={['top']}>
      <Screen>
        <Header title="Поставка за рафт" sub={`Една снимка на инструментите и мерки · ${SHELF_INFO.time}`} />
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
  [
    'Снимка отгоре',
    'Всички инструменти на светла повърхност, без да се допират. Ако ги сложите на лист на квадратчета от 10 мм, размерите се мерят сами. Телефонът успореден на масата.',
  ],
  ['Очертанията', 'Проверявате дали всеки инструмент е намерен. Докосване маха грешна линия или добавя пропуснат инструмент.'],
  ['Мерки', 'Дължината и дълбочината на рафта и дебелината на всеки инструмент (без лист на квадратчета: и дължината и ширината му).'],
  ['Подредба', 'Инструментите се подреждат сами, а вие ги местите и въртите, където искате.'],
  ['Поставката', 'Гнездо за всеки инструмент с 1 мм хлабина и два полукръгли изреза за пръстите. Печата се без подпори.'],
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
  fill: { width: '100%', height: '100%' },
  busy: {
    position: 'absolute',
    left: 0,
    right: 0,
    top: 0,
    bottom: 0,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: radius.md,
    backgroundColor: c.glass,
  },
  tool: { width: '100%', height: 200, borderRadius: radius.md, backgroundColor: c.surface2 },
  arrange: { flex: 1, padding: space.lg, gap: space.md },
  row: { flexDirection: 'row', gap: space.md },
}));
