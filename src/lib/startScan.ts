import { router } from 'expo-router';

import { aiAvailable, BOX_INFO, CAD_INFO, photoAvailable, PRO_INFO, SHELF_INFO } from './prefs';
import { showDialog } from './dialog';

/**
 * Нов модел от бутона "+" в средата на лентата и от празния списък: потребителят избира начина, както на началния
 * екран (AI модел от видео или от снимка, ако са налични, инженерният режим, кутия, поставка за рафт).
 */
export function startScan() {
  showDialog('Какъв модел?', undefined, [
    ...(aiAvailable()
      ? [{ text: PRO_INFO.single.label, sub: `${PRO_INFO.single.time} · видео около предмета`, icon: 'sparkles-outline', onPress: () => router.push('/capture') }]
      : []),
    ...(photoAvailable()
      ? [{ text: 'ИИ модел от снимка', sub: `${PRO_INFO.photo.time} · една снимка, гърбът се предполага`, icon: 'image-outline', onPress: () => router.push('/photo') }]
      : []),
    { text: CAD_INFO.label, sub: `${CAD_INFO.time} · детайл 1:1 от снимки и шублер`, icon: 'construct-outline', onPress: () => router.push('/engineer') },
    { text: 'Кутия за предмет', sub: `${BOX_INFO.time} · снимка отгоре и мерки`, icon: 'archive-outline', onPress: () => router.push('/box') },
    { text: SHELF_INFO.label, sub: `${SHELF_INFO.time} · гнездо за всеки инструмент`, icon: 'grid-outline', onPress: () => router.push('/shelf') },
    { text: 'Отказ', style: 'cancel' as const },
  ]);
}
