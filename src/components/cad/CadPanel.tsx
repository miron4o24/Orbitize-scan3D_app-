import Ionicons from '@expo/vector-icons/Ionicons';
import { File, Paths } from 'expo-file-system';
import { Image } from 'expo-image';
import { router } from 'expo-router';
import * as Sharing from 'expo-sharing';
import { useEffect, useState, type ReactNode } from 'react';
import { Modal, Pressable, Text, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import { Button, Card, ErrorText, IconButton, Row, Section, Small, type IconName } from '@/components/ui';
import {
  authHeaders,
  cadCheck,
  cadCheckUrl,
  cadPhotoUrl,
  downloadCadFile,
  errorText,
  type CadCheck,
  type CadChecked,
  type CadFile,
  type CadPhoto,
  type CadReport,
} from '@/lib/api';
import { font, makeStyles, radius, space, useColors } from '@/theme';

import { mmText } from './Measure';
import { ZoomTap } from './ZoomTap';

// Построеният детайл на екрана за преглед: размерът, кое е измерено и кое оценено, проверката по снимките,
// техническият чертеж и файловете за CAD програмите.

const FILES: { name: CadFile; title: string; sub: string; mime: string; icon: IconName }[] = [
  { name: 'part.step', title: 'STEP за CAD', sub: 'SolidWorks, Fusion, FreeCAD, Onshape', mime: 'application/step', icon: 'cube-outline' },
  { name: 'drawing.pdf', title: 'Чертеж PDF', sub: 'за печат, с всички размери и основен надпис', mime: 'application/pdf', icon: 'document-text-outline' },
  { name: 'drawing.dxf', title: 'Чертеж DXF', sub: 'AutoCAD, LibreCAD, FreeCAD: 1:1, на слоеве', mime: 'image/vnd.dxf', icon: 'layers-outline' },
  { name: 'part.py', title: 'Кодът на модела', sub: 'CadQuery: всеки размер е число най-горе', mime: 'text/x-python', icon: 'code-slash-outline' },
  { name: 'part.stl', title: 'STL в милиметри', sub: 'за печат, в реален размер', mime: 'model/stl', icon: 'print-outline' },
];

// Само за пластина с едно сечение по цялата дебелина (сървър app/cad/cut.py).
const cutFile = (mm: number): (typeof FILES)[number] => ({
  name: 'cut.dxf', title: 'За лазерно рязане', sub: `DXF 1:1 само с линиите за рязане, лист ${mmText(mm)} мм`, mime: 'image/vnd.dxf', icon: 'cut-outline',
});

const SHEET = 420 / 297; // лист A3 (A2 и A1 са със същите пропорции)

type Props = { scanId: string; jobId: string; title: string; cad: CadReport; stamp: string };

export function CadPanel({ scanId, jobId, title, cad, stamp }: Props) {
  const s = useStyles();
  const [busy, setBusy] = useState<CadFile | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function share(f: (typeof FILES)[number]) {
    setBusy(f.name);
    setError(null);
    try {
      const file = new File(Paths.cache, f.name.replace('.', `-${jobId.slice(0, 8)}.`));
      if (file.exists) file.delete();
      await downloadCadFile(jobId, f.name, file);
      await Sharing.shareAsync(file.uri, { mimeType: f.mime, dialogTitle: f.title });
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <Section label="CAD детайл">
      <Card style={s.list}>
        <Row label="Размер" value={`${cad.size_mm.map(mmText).join(' × ')} мм`} />
        <Row label="Измерени с шублер" value={String(cad.measured)} />
        <Row label="Оценени от снимките" value={String(cad.estimated)} last />
      </Card>
      <PhotoCheck key={stamp} jobId={jobId} stamp={stamp} />
      <Drawing key={`${stamp} ${title}`} jobId={jobId} />
      <View style={s.files}>
        {(cad.cut_mm ? [...FILES, cutFile(cad.cut_mm)] : FILES).map((f) => (
          <Button
            key={f.name}
            title={f.title}
            sub={f.sub}
            icon={f.icon}
            variant={f.name === 'part.step' ? 'primary' : 'secondary'}
            loading={busy === f.name}
            disabled={!!busy && busy !== f.name}
            onPress={() => share(f)}
          />
        ))}
      </View>
      {error && <ErrorText>{error}</ErrorText>}
      <Button
        title="Промени мерките или елементите"
        icon="create-outline"
        variant="ghost"
        onPress={() => router.push({ pathname: '/engineer', params: { scan: scanId } })}
      />
    </Section>
  );
}

/* Проверката по снимките: ръбовете на готовия детайл, гледан през камерата на всяка снимка, върху нея, и колко мм встрани
   е очертанието ѝ. Първото отваряне отнема около половин минута. За тяло на въртене и по-стар сървър: описанието върху
   снимките. */
function PhotoCheck({ jobId, stamp }: { jobId: string; stamp: string }) {
  const s = useStyles();
  const c = useColors();
  const [check, setCheck] = useState<CadCheck | null>(null);
  const [at, setAt] = useState(0);
  const [ratio, setRatio] = useState(4 / 3);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    let live = true;
    cadCheck(jobId)
      .catch(() => ({ photos: [], stamp: '' }))
      .then((got) => {
        if (!live) return;
        setCheck(got);
        setAt(Math.max(0, got.photos.findIndex((p) => p.differs)));
      });
    return () => {
      live = false;
    };
  }, [jobId]);

  if (check && !check.photos.length)
    return (
      <View style={s.box}>
        <Text style={s.label}>Проверка върху снимките</Text>
        <Small>Оранжевото е построеният детайл. Трябва да лежи точно върху ръбовете на снимката.</Small>
        {(['top', 'front', 'right'] as const).map((v) => (
          <CheckPhoto key={v} jobId={jobId} photo={v} stamp={stamp} />
        ))}
      </View>
    );
  const now = check?.photos[at];
  const wrong = check?.photos.filter((p) => p.differs) ?? [];
  const picture = now && (
    <Image
      source={{ uri: cadCheckUrl(jobId, now.photo, check.stamp), headers: authHeaders() }}
      style={s.fill}
      contentFit="contain"
      transition={150}
      onLoad={(e) => setRatio(e.source.width / e.source.height)}
    />
  );
  return (
    <View style={s.box}>
      <Text style={s.label}>Проверка по снимките</Text>
      {check ? (
        <View style={s.verdict}>
          <Ionicons name={wrong.length ? 'alert-circle-outline' : 'checkmark-circle-outline'} size={20} color={wrong.length ? c.danger : c.success} />
          <Text style={s.verdictText}>{verdict(check.photos)}</Text>
        </View>
      ) : (
        <Small>Готовият детайл се сравнява със снимките…</Small>
      )}
      <Pressable style={[s.photo, { aspectRatio: ratio }]} disabled={!now} onPress={() => setOpen(true)} accessibilityRole="imagebutton" accessibilityLabel="Отвори снимката на цял екран">
        {picture}
      </Pressable>
      {check && now && (
        <>
          <View style={s.chips} accessibilityRole="tablist">
            {check.photos.map((p, i) => (
              <Pressable
                key={p.photo}
                style={[s.chip, i === at && s.chipOn]}
                onPress={() => setAt(i)}
                accessibilityRole="tab"
                accessibilityState={{ selected: i === at }}
              >
                {p.differs && <Ionicons name="alert-circle" size={14} color={i === at ? c.onPrimary : c.danger} />}
                <Text style={[s.chipText, i === at && s.chipTextOn]}>
                  {p.title} {mmText(p.off)}
                </Text>
              </Pressable>
            ))}
          </View>
          <Small>
            Оранжевото е готовият детайл, гледан от мястото на камерата{wrong.length ? '; червеното е там, където снимката е различна' : ''}. Числото е средното
            разстояние между двете очертания в мм.
          </Small>
        </>
      )}
      <Full open={open} onClose={() => setOpen(false)} ratio={ratio} label="Проверка по снимката">
        {picture}
      </Full>
    </View>
  );
}

function verdict(photos: CadChecked[]): string {
  const wrong = photos.filter((p) => p.differs).map((p) => p.title);
  if (wrong.length)
    return `Детайлът се различава на ${wrong.length > 1 ? 'снимките' : 'снимката'} ${wrong.join(', ')}. Проверете дали има сгрешена мярка или пропуснат елемент.`;
  const mean = photos.reduce((sum, p) => sum + p.off, 0) / photos.length;
  return `Детайлът ляга върху ${photos.length > 1 ? `всичките ${photos.length} снимки` : 'снимката'}: средно на ${mmText(Math.round(mean * 100) / 100)} мм от очертанията.`;
}

/* Картинка на цял екран, която се увеличава с два пръста. */
function Full({ open, onClose, ratio, label, children }: { open: boolean; onClose: () => void; ratio: number; label: string; children: ReactNode }) {
  const s = useStyles();
  return (
    <Modal visible={open} animationType="fade" statusBarTranslucent navigationBarTranslucent onRequestClose={onClose}>
      <SafeAreaProvider>
        <SafeAreaView style={s.full}>
          <IconButton icon="close" label="Затвори" onPress={onClose} />
          <View style={s.middle}>
            <ZoomTap ratio={ratio} onTap={() => {}} label={label} style={s.zoom}>
              {children}
            </ZoomTap>
            <Small>Увеличете с два пръста или с бутоните.</Small>
          </View>
        </SafeAreaView>
      </SafeAreaProvider>
    </Modal>
  );
}

/* Техническият чертеж; докосване го отваря на цял екран, където се увеличава. Сървърът го прави при първото отваряне и
   след преименуване (няколко секунди); без него панелът остава с файловете. */
function Drawing({ jobId }: { jobId: string }) {
  const s = useStyles();
  const [uri, setUri] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    let live = true;
    const file = new File(Paths.cache, `drawing-view-${jobId.slice(0, 8)}.png`);
    if (file.exists) file.delete();
    downloadCadFile(jobId, 'drawing.png', file)
      .then(() => live && setUri(file.uri))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [jobId]);
  if (failed) return null;
  return (
    <View style={s.box}>
      <Text style={s.label}>Технически чертеж</Text>
      <Pressable style={s.sheet} disabled={!uri} onPress={() => setOpen(true)} accessibilityRole="imagebutton" accessibilityLabel="Отвори чертежа на цял екран">
        {uri && <Image source={{ uri }} style={s.fill} contentFit="contain" cachePolicy="none" transition={150} />}
      </Pressable>
      <Small>{uri ? 'Докоснете го, за да го увеличите. Със * са размерите, оценени от снимките.' : 'Чертежът се прави…'}</Small>
      <Full open={open} onClose={() => setOpen(false)} ratio={SHEET} label="Технически чертеж на детайла">
        {uri && <Image source={{ uri }} style={s.fill} contentFit="contain" cachePolicy="none" allowDownscaling={false} />}
      </Full>
    </View>
  );
}

/* Снимка с построения детайл върху нея; ако тази страна не е снимана, не се показва. */
function CheckPhoto({ jobId, photo, stamp }: { jobId: string; photo: CadPhoto; stamp: string }) {
  const s = useStyles();
  const [missing, setMissing] = useState(false);
  if (missing) return null;
  return (
    <Image
      source={{ uri: cadPhotoUrl(jobId, photo, stamp), headers: authHeaders() }}
      style={[s.photo, s.plain]}
      contentFit="contain"
      transition={150}
      onError={() => setMissing(true)}
    />
  );
}

const useStyles = makeStyles((c) => ({
  list: { paddingVertical: 0 },
  box: { gap: 4 },
  sheet: { width: '100%', aspectRatio: SHEET, borderRadius: radius.sm, overflow: 'hidden', backgroundColor: '#fff', borderWidth: 1, borderColor: c.line },
  full: { flex: 1, padding: space.md, backgroundColor: c.bg },
  middle: { flex: 1, justifyContent: 'center', gap: space.md },
  zoom: { backgroundColor: '#fff' },
  fill: { width: '100%', height: '100%' },
  files: { gap: space.sm },
  label: { color: c.text, fontFamily: font.semibold, fontSize: 15, marginTop: space.sm },
  photo: { width: '100%', borderRadius: radius.sm, overflow: 'hidden', backgroundColor: c.surface2 },
  plain: { aspectRatio: 4 / 3 },
  verdict: { flexDirection: 'row', alignItems: 'flex-start', gap: space.sm, marginBottom: 4 },
  verdictText: { flex: 1, color: c.text, fontFamily: font.regular, fontSize: 14.5, lineHeight: 20 },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginVertical: 4 },
  chip: { flexDirection: 'row', alignItems: 'center', gap: 5, borderWidth: 1, borderColor: c.lineStrong, borderRadius: radius.sm, paddingHorizontal: 10, height: 34 },
  chipOn: { backgroundColor: c.accent, borderColor: c.accent },
  chipText: { fontFamily: font.monoMedium, fontSize: 13, color: c.text },
  chipTextOn: { color: c.onPrimary },
}));
