import { File, Paths } from 'expo-file-system';
import { Image } from 'expo-image';
import { router } from 'expo-router';
import * as Sharing from 'expo-sharing';
import { useEffect, useState } from 'react';
import { Modal, Pressable, Text, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import { Button, Card, ErrorText, IconButton, Row, Section, Small, type IconName } from '@/components/ui';
import { authHeaders, cadPhotoUrl, downloadCadFile, errorText, type CadFile, type CadPhoto, type CadReport } from '@/lib/api';
import { font, makeStyles, radius, space } from '@/theme';

import { mmText } from './Measure';
import { ZoomTap } from './ZoomTap';

// Построеният детайл на екрана за преглед: размерът, кое е измерено и кое оценено, техническият чертеж, файловете за
// CAD програмите и проверката върху снимките.

const FILES: { name: CadFile; title: string; sub: string; mime: string; icon: IconName }[] = [
  { name: 'part.step', title: 'STEP за CAD', sub: 'SolidWorks, Fusion, FreeCAD, Onshape', mime: 'application/step', icon: 'cube-outline' },
  { name: 'drawing.pdf', title: 'Чертеж PDF', sub: 'за печат, с всички размери и основен надпис', mime: 'application/pdf', icon: 'document-text-outline' },
  { name: 'drawing.dxf', title: 'Чертеж DXF', sub: 'AutoCAD, LibreCAD, FreeCAD: 1:1, на слоеве', mime: 'image/vnd.dxf', icon: 'layers-outline' },
  { name: 'part.py', title: 'Кодът на модела', sub: 'CadQuery: всеки размер е число най-горе', mime: 'text/x-python', icon: 'code-slash-outline' },
  { name: 'part.stl', title: 'STL в милиметри', sub: 'за печат, в реален размер', mime: 'model/stl', icon: 'print-outline' },
];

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
      <Drawing key={`${stamp} ${title}`} jobId={jobId} />
      <View style={s.files}>
        {FILES.map((f) => (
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
      <Text style={s.label}>Проверка върху снимките</Text>
      <Small>Оранжевото е построеният детайл. Трябва да лежи точно върху ръбовете на снимката.</Small>
      {(['top', 'front', 'right'] as const).map((v) => (
        <CheckPhoto key={v} jobId={jobId} photo={v} stamp={stamp} />
      ))}
    </Section>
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
      <Modal visible={open} animationType="fade" statusBarTranslucent navigationBarTranslucent onRequestClose={() => setOpen(false)}>
        <SafeAreaProvider>
          <SafeAreaView style={s.full}>
            <IconButton icon="close" label="Затвори чертежа" onPress={() => setOpen(false)} />
            <View style={s.middle}>
              <ZoomTap ratio={SHEET} onTap={() => {}} label="Технически чертеж на детайла" style={s.zoom}>
                {uri && <Image source={{ uri }} style={s.fill} contentFit="contain" cachePolicy="none" allowDownscaling={false} />}
              </ZoomTap>
              <Small>Увеличете с два пръста или с бутоните.</Small>
            </View>
          </SafeAreaView>
        </SafeAreaProvider>
      </Modal>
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
      style={s.photo}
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
  photo: { width: '100%', aspectRatio: 4 / 3, borderRadius: radius.sm, backgroundColor: c.surface2 },
}));
