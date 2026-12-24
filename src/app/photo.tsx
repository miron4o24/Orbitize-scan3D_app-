import Ionicons from '@expo/vector-icons/Ionicons';
import { File } from 'expo-file-system';
import { Image } from 'expo-image';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import * as ImagePicker from 'expo-image-picker';
import { router } from 'expo-router';
import { useState } from 'react';
import { Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, Card, ErrorText, Field, H3, Header, Screen, Segmented, Small } from '@/components/ui';
import { errorText, type PhotoModel } from '@/lib/api';
import { showDialog } from '@/lib/dialog';
import { PRO_INFO } from '@/lib/prefs';
import { createScan, deleteScan, photosDir, updateScan } from '@/lib/scans';
import { currentUserId, useSession } from '@/lib/session';
import { font, makeStyles, radius, space, useColors } from '@/theme';

// ИИ модел от една снимка (сървър app/photo3d.py), безплатно: предметът се изрязва от снимката, а Direct3D-V3 (безплатна
// видеокарта) или TripoSR (на сървъра) изгражда целия предмет и предполага гърба. Реалният размер (най-дълга страна) се задава тук или после в прегледа.
// Качването и следенето са като при видеото (processing/[id]).

const SIDE = 2048; // по-голямото е само по-бавно качване: сървърът изпраща 1024 px

type Picked = { uri: string; width: number; height: number };

// Само за собственика: кой ИИ да направи модела (за сравнения). Авто: сървърът пробва Direct3D-V3, TRELLIS.2, TRELLIS, TripoSR поред.
const MODELS: { value: PhotoModel | 'auto'; label: string }[] = [
  { value: 'auto', label: 'Авто' },
  { value: 'direct3d', label: 'Direct3D' },
  { value: 'trellis2', label: 'TRELLIS.2' },
  { value: 'trellis', label: 'TRELLIS' },
  { value: 'triposr', label: 'TripoSR' },
];
const MODEL_NOTE: Record<PhotoModel | 'auto', string> = {
  auto: 'Първият достъпен: Direct3D-V3, TRELLIS.2, TRELLIS, TripoSR.',
  direct3d: 'Най-подробната форма. Цветовете са от снимката, а на гърба са предположени.',
  trellis2: 'Подробен, с цветове и на гърба. Безплатната видеокарта стига за 1-2 модела на ден.',
  trellis: 'По-старият TRELLIS на безплатната видеокарта, по-груб.',
  triposr: 'На сървъра, без ограничение, най-грубият.',
};

export default function PhotoScreen() {
  const s = useStyles();
  const c = useColors();
  const [picked, setPicked] = useState<Picked | null>(null);
  const [mmInput, setMmInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const session = useSession();
  const owner = session?.kind === 'account' && session.user.owner === true;
  const [model, setModel] = useState<PhotoModel | 'auto'>('auto');

  const mm = Number(mmInput.replace(',', '.'));
  const mmValid = !mmInput.trim() || (Number.isFinite(mm) && mm >= 5 && mm <= 2000);

  async function pick(camera: boolean) {
    setError(null);
    try {
      if (camera) {
        const perm = await ImagePicker.requestCameraPermissionsAsync();
        if (!perm.granted) return setError('Разрешете камерата от настройките на телефона.');
      }
      const opts: ImagePicker.ImagePickerOptions = { mediaTypes: ['images'], quality: 1, allowsEditing: false };
      const got = camera ? await ImagePicker.launchCameraAsync(opts) : await ImagePicker.launchImageLibraryAsync(opts);
      if (got.canceled || !got.assets?.length) return;
      const a = got.assets[0];
      setPicked({ uri: a.uri, width: a.width, height: a.height });
    } catch (e) {
      setError(errorText(e));
    }
  }

  async function start() {
    if (!picked || !mmValid) return;
    setBusy(true);
    setError(null);
    const scan = createScan(currentUserId() ?? undefined, 'photo');
    try {
      const big = Math.max(picked.width, picked.height) > SIDE;
      const fit = picked.width >= picked.height ? { width: SIDE, height: null } : { width: null, height: SIDE };
      const ctx = ImageManipulator.manipulate(picked.uri);
      const image = await (big ? ctx.resize(fit) : ctx).renderAsync();
      const out = await image.saveAsync({ format: SaveFormat.JPEG, compress: 0.92 });
      new File(out.uri).moveSync(new File(photosDir(scan.id), 'photo.jpg'));
      updateScan(scan.id, {
        status: 'uploading',
        photoCount: 1,
        title: 'Модел от снимка',
        ...(mmInput.trim() && { longestMm: mm }),
        ...(owner && model !== 'auto' && { aiModel: model }),
      });
      router.replace({ pathname: '/processing/[id]', params: { id: scan.id, auto: '1' } });
    } catch (e) {
      deleteScan(scan.id);
      setError(errorText(e));
      setBusy(false);
    }
  }

  const about = () =>
    showDialog(
      'Как работи',
      'Предметът се изрязва от снимката и изкуственият интелект изгражда целия предмет, като предполага невидимата страна. Видимата страна взима цветовете и надписите направо от снимката; гърбът е най-вероятното, не измерено. Безплатно: първите няколко модела за деня са с по-добрия модел (TRELLIS), после с по-простия на сървъра (TripoSR). За точен модел на всички страни използвайте ИИ модела от видео.',
    );

  return (
    <SafeAreaView style={s.safe} edges={['top']}>
      <Screen>
        <Header title="ИИ модел от снимка" sub={`Една снимка, гърбът се предполага · ${PRO_INFO.photo.time}`} />

        {picked ? (
          <Card style={s.card}>
            <Image source={{ uri: picked.uri }} style={[s.preview, { aspectRatio: picked.width / picked.height }]} contentFit="contain" />
            <Button title="Друга снимка" icon="images-outline" variant="ghost" onPress={() => setPicked(null)} disabled={busy} />
          </Card>
        ) : (
          <Card style={s.card}>
            {TIPS.map(([icon, text]) => (
              <View key={text} style={s.tip}>
                <Ionicons name={icon} size={18} color={c.accent} />
                <Small style={s.flex}>{text}</Small>
              </View>
            ))}
          </Card>
        )}

        {picked && (
          <Card style={s.mmRow}>
            <View style={s.flex}>
              <H3>Реален размер</H3>
              <Small>Най-дългата страна в мм. Може и после.</Small>
            </View>
            <View style={[s.mmBox, !mmValid && s.mmInvalid]}>
              <Field style={s.mm} value={mmInput} onChangeText={setMmInput} keyboardType="decimal-pad" placeholder="—" accessibilityLabel="Най-дълга страна в милиметри" />
              <Text style={s.mmUnit}>мм</Text>
            </View>
          </Card>
        )}
        {picked && owner && (
          <Card style={s.card}>
            <H3>ИИ модел</H3>
            <Segmented options={MODELS} value={model} onChange={setModel} />
            <Small>{MODEL_NOTE[model]} Само за собственика.</Small>
          </Card>
        )}
        {!mmValid && <Small style={s.danger}>Въведете размер от 5 до 2000 мм или оставете празно.</Small>}
        {error && <ErrorText>{error}</ErrorText>}

        {picked ? (
          <Button title="Направи 3D модел" variant="brand" size="lg" icon="sparkles-outline" onPress={start} loading={busy} disabled={!mmValid} />
        ) : (
          <>
            <Button title="Снимай" variant="brand" size="lg" icon="camera-outline" onPress={() => pick(true)} />
            <Button title="Избери от галерията" variant="secondary" icon="images-outline" onPress={() => pick(false)} />
          </>
        )}
        <Button title="Как работи" variant="ghost" icon="information-circle-outline" onPress={about} />
        <Button title="Назад" variant="ghost" onPress={() => router.back()} disabled={busy} />
      </Screen>
    </SafeAreaView>
  );
}

const TIPS: [React.ComponentProps<typeof Ionicons>['name'], string][] = [
  ['scan-outline', 'Целият предмет в кадъра, с малко място около него, да заема поне половината от снимката.'],
  ['eye-outline', 'Отпред и леко отгоре: колкото повече страни се виждат, толкова по-малко се предполага.'],
  ['sunny-outline', 'Равна светлина, без силни сенки. Фонът може да е какъвто и да е: предметът се изрязва.'],
];

const useStyles = makeStyles((c) => ({
  safe: { flex: 1, backgroundColor: c.bg },
  flex: { flex: 1 },
  card: { gap: space.md },
  tip: { flexDirection: 'row', gap: space.md, alignItems: 'flex-start' },
  preview: { width: '100%', maxHeight: 360, borderRadius: radius.sm, backgroundColor: c.surface2 },
  mmRow: { flexDirection: 'row', alignItems: 'center', gap: space.md },
  mmBox: {
    width: 112,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: c.surface2,
    borderRadius: radius.sm,
    borderWidth: 1,
    borderColor: c.lineStrong,
    paddingRight: space.md,
  },
  mmInvalid: { borderColor: c.danger },
  mm: { flex: 1, minWidth: 0, textAlign: 'right', fontFamily: font.monoMedium, fontSize: 16, backgroundColor: 'transparent', borderWidth: 0, paddingRight: 6 },
  mmUnit: { fontFamily: font.mono, fontSize: 13, color: c.muted },
  danger: { color: c.danger },
}));
