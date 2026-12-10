import Ionicons from '@expo/vector-icons/Ionicons';
import { File, Paths } from 'expo-file-system';
import { Image } from 'expo-image';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, Switch, Text, View } from 'react-native';
import type { Object3D } from 'three';

import { ModelView } from '@/components/ModelView';
import { Button, Card, ErrorText, Header, Row, Screen, Section, Small } from '@/components/ui';
import {
  authHeaders,
  cadPhotoUrl,
  cadTap,
  downloadCadPreview,
  errorText,
  type CadOp,
  type CadPhoto,
  type CadState,
} from '@/lib/api';
import { parseGlb } from '@/lib/model';
import { ZoomTap } from './ZoomTap';
import { font, makeStyles, radius, space, useColors } from '@/theme';
import { showDialog } from '@/lib/dialog';

// "Какво виждам": снимките с разпознатото очертание, детайлът в 3D по оценките (за да се види, че е разчетен
// правилно: посоки, стъпала, отвори) и списъкът на елементите, които могат да се махнат, обърнат или добавят.

const PHOTO_TITLE: Record<CadPhoto, string> = {
  top: 'Отгоре',
  front: 'Отпред',
  back: 'Отзад',
  right: 'Отдясно',
  left: 'Отляво',
  bottom: 'Отдолу',
};

/* Снимките, на които има бутони за обръщане: първата от всяка двойка отстрани (обръщането важи и за другата). */
function flippable(views: CadPhoto[]): CadPhoto[] {
  const out: CadPhoto[] = [];
  for (const pair of [
    ['front', 'back'],
    ['right', 'left'],
  ] as const) {
    const first = pair.find((p) => views.includes(p));
    if (first) out.push(first);
  }
  return out;
}

export function Review({
  jobId,
  state,
  busy,
  error,
  onOp,
  onNext,
  onRetake,
}: {
  jobId: string;
  state: CadState;
  busy: boolean;
  error: string | null;
  onOp: (op: CadOp) => void;
  onNext: () => void;
  onRetake?: () => void; // няма при промяна на построен детайл
}) {
  const s = useStyles();
  const c = useColors();
  const turned = state.design.kind === 'turned';
  const left = state.questions.filter((q) => q.src !== 'measured').length;
  const canFlip = flippable(state.views);

  return (
    <Screen>
      <Header kicker="Инженерен CAD · проверка" title="Какво виждам" sub="Проверете, че предметът е разчетен правилно. Подробните мерки идват после, по една." />

      <Section label="В 3D (по оценките от снимките)">
        <Preview key={state.stamp} jobId={jobId} stamp={state.stamp} />
        <Small>Завъртете го с пръст. Ако нещо е наобратно (стъпалото отдолу, отворът в грешния край), обърнете снимката отпред или отдясно по-долу.</Small>
        {!turned && (
          <>
            <Card style={s.list}>
              <Row
                label="Релеф от снимките"
                last
                right={
                  <Switch
                    value={state.design.relief !== 'off'}
                    onValueChange={(v) => onOp({ relief: v ? 'on' : 'off' })}
                    disabled={busy}
                    trackColor={{ true: c.accentStrong, false: c.surface3 }}
                    thumbColor={c.text2}
                    ios_backgroundColor={c.surface3}
                    accessibilityLabel="Релеф от снимките"
                  />
                }
              />
            </Card>
            <Small>Изпъкналото по лицата отгоре и отдолу (монета, надпис) от снимките. Изключете го, ако шарката е само цвят: стикер, печат, дърво.</Small>
          </>
        )}
      </Section>

      <Section label="Снимките с очертанието">
        {state.views.map((v) => (
          <Card key={v} style={s.photoCard}>
            <View style={s.photoHead}>
              <Text style={s.photoTitle}>{PHOTO_TITLE[v]}</Text>
              {canFlip.includes(v) && (
                <View style={s.flipRow}>
                  <Pressable style={s.chip} onPress={() => onOp({ flip: [v, 0] })} disabled={busy} accessibilityRole="button" accessibilityLabel="Обърни ляво-дясно">
                    <Ionicons name="swap-horizontal" size={16} color={c.text2} />
                  </Pressable>
                  <Pressable style={s.chip} onPress={() => onOp({ flip: [v, 1] })} disabled={busy} accessibilityRole="button" accessibilityLabel="Обърни горе-долу">
                    <Ionicons name="swap-vertical" size={16} color={c.text2} />
                  </Pressable>
                </View>
              )}
            </View>
            <TapPhoto jobId={jobId} photo={v} stamp={state.stamp} busy={busy} onRemove={(id) => onOp({ remove: id })} />
          </Card>
        ))}
        <Small>Оранжевото е това, което ще се построи. Отвор, който го няма (отблясък от светкавицата), докоснете, за да го махнете. Ако очертанието не пасва на предмета, снимайте отново.</Small>
        {onRetake && <Button title="Снимай отново" icon="camera-outline" variant="ghost" onPress={onRetake} disabled={busy} />}
      </Section>

      {error && <ErrorText>{error}</ErrorText>}
      <Button
        title={left ? `Към мерките (${left})` : 'Построй модела'}
        sub="с шублер, по една"
        variant="brand"
        size="lg"
        icon="resize-outline"
        loading={busy}
        onPress={onNext}
      />
    </Screen>
  );
}

/* Снимката с очертанието: докоснат отвор (джоб, канал), който го няма на предмета, се маха след потвърждение. */
function TapPhoto({ jobId, photo, stamp, busy, onRemove }: { jobId: string; photo: CadPhoto; stamp: string; busy: boolean; onRemove: (id: string) => void }) {
  const s = useStyles();
  const c = useColors();
  const [looking, setLooking] = useState(false);
  const [hint, setHint] = useState<string | null>(null);

  async function tap(x: number, y: number) {
    if (busy || looking) return;
    setLooking(true);
    setHint(null);
    try {
      const hit = await cadTap(jobId, photo, x, y);
      if (!hit.id) {
        setHint('Там няма отвор. Докоснете вътре в оранжевия кръг или контур на отвора.');
        return;
      }
      const id = hit.id;
      showDialog('Да махна ли този елемент?', `${hit.text ?? 'Отвор'}: ако го няма на предмета (например отблясък от светкавицата), моделът ще е без него.`, [
        { text: 'Отказ', style: 'cancel' },
        { text: 'Махни', style: 'destructive', onPress: () => onRemove(id) },
      ]);
    } catch (err) {
      setHint(errorText(err));
    } finally {
      setLooking(false);
    }
  }

  return (
    <>
      <View>
        <ZoomTap ratio={4 / 3} disabled={busy || looking} onTap={tap} label={`${PHOTO_TITLE[photo]}: докоснете отвор, за да го махнете`}>
          <Image source={{ uri: cadPhotoUrl(jobId, photo, stamp), headers: authHeaders() }} style={s.fill} contentFit="contain" transition={150} />
        </ZoomTap>
        {looking && (
          <View style={s.tapBusy} pointerEvents="none">
            <ActivityIndicator color={c.accent} />
          </View>
        )}
      </View>
      {hint && <Small>{hint}</Small>}
    </>
  );
}

/* 3D по оценките: създава се наново (key) при всяка промяна на описанието. */
function Preview({ jobId, stamp }: { jobId: string; stamp: string }) {
  const s = useStyles();
  const c = useColors();
  const [model, setModel] = useState<Object3D | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    const file = new File(Paths.cache, `cad-preview-${jobId}-${stamp}.glb`);
    (async () => {
      try {
        if (!file.exists) await downloadCadPreview(jobId, file);
        const m = await parseGlb(file, `cad-${jobId}-${stamp}`);
        if (!cancelled) setModel(m);
      } catch (e) {
        if (!cancelled) setError(errorText(e));
      } finally {
        if (file.exists) file.delete();
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [jobId, stamp]);
  return (
    <View style={s.preview}>
      {model ? (
        <ModelView model={model} wireframe={false} background={c.viewer} />
      ) : error ? (
        <View style={s.center}>
          <Small>{error}</Small>
        </View>
      ) : (
        <View style={s.center}>
          <ActivityIndicator color={c.accent} />
        </View>
      )}
    </View>
  );
}

// --- Добавяне на елемент -------------------------------------------------------------------------------------------

const useStyles = makeStyles((c) => ({
  flex: { flex: 1 },
  list: { paddingVertical: 0 },
  item: { flexDirection: 'row', alignItems: 'center', gap: space.md, paddingVertical: space.md },
  itemLine: { borderBottomWidth: 1, borderBottomColor: c.line },
  itemText: { flex: 1, color: c.text, fontFamily: font.regular, fontSize: 14.5, lineHeight: 20 },
  chip: {
    minWidth: 36,
    height: 32,
    paddingHorizontal: 10,
    borderRadius: radius.sm,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: c.surface2,
    borderWidth: 1,
    borderColor: c.line,
  },
  chipText: { color: c.text2, fontFamily: font.monoMedium, fontSize: 12.5 },
  photoCard: { gap: space.sm, padding: space.sm },
  photoHead: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: space.sm, paddingTop: 4 },
  photoTitle: { color: c.text, fontFamily: font.semibold, fontSize: 14.5 },
  flipRow: { flexDirection: 'row', gap: space.sm },
  photo: { width: '100%', aspectRatio: 4 / 3, borderRadius: radius.sm, overflow: 'hidden', backgroundColor: c.surface2 },
  fill: { width: '100%', height: '100%' },
  tapBusy: { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, alignItems: 'center', justifyContent: 'center', backgroundColor: c.backdrop },
  preview: { height: 260, borderRadius: radius.md, overflow: 'hidden', backgroundColor: c.surface2 },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: space.lg },
  add: { gap: space.md },
  addTitle: { color: c.text, fontFamily: font.semibold, fontSize: 15 },
  addButtons: { flexDirection: 'row', gap: space.md },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: space.sm },
  pick: { paddingHorizontal: 12, height: 34, borderRadius: radius.sm, justifyContent: 'center', borderWidth: 1, borderColor: c.lineStrong, backgroundColor: c.surface },
  pickOn: { backgroundColor: c.accentSoft, borderColor: c.accentLine },
  pickText: { color: c.text2, fontFamily: font.medium, fontSize: 13 },
  pickTextOn: { color: c.accent },
}));
