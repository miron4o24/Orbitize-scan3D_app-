import * as IntentLauncher from 'expo-intent-launcher';
import { Linking, Platform } from 'react-native';

import { arLink } from './api';

// AR в приложението: Scene Viewer на Google (част от „Google Play Services for AR“, ARCore) поставя модела на пода
// или масата в реалния му размер (resizable=false: не може да се мащабира). Сървърът прави файла по изискванията му
// (сървър app/ar.py: метри, без цветове на върховете, до 60 хил. триъгълника) и дава подписан линк, който Scene Viewer
// тегли сам. Без ARCore (или без Android) се отваря страницата с model-viewer в браузъра: тя показва модела в 3D и
// казва какво липсва за AR.
const SCENE_VIEWER = 'https://arvr.google.com/scene-viewer/1.0';
const ARCORE = 'com.google.ar.core';

export async function viewInRoom(jobId: string, longestMm: number, title: string) {
  const { url, page } = await arLink(jobId, longestMm);
  const browser = `${page}?title=${encodeURIComponent(title.slice(0, 100))}`;
  if (Platform.OS !== 'android') return Linking.openURL(browser);
  const data =
    `${SCENE_VIEWER}?file=${encodeURIComponent(url)}&mode=ar_only&resizable=false` +
    `&title=${encodeURIComponent(title.slice(0, 60))}&browser_fallback_url=${encodeURIComponent(browser)}`;
  try {
    await IntentLauncher.startActivityAsync('android.intent.action.VIEW', { data, packageName: ARCORE });
  } catch {
    await Linking.openURL(browser); // няма ARCore на телефона
  }
}
