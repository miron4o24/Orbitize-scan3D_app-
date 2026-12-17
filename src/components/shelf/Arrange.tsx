import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { PanResponder, View, type PanResponderInstance } from 'react-native';
import Svg, { Polygon, Rect, Text as SvgText } from 'react-native-svg';

import type { ShelfLayout, ShelfSpot } from '@/lib/api';
import { font, useColors } from '@/theme';

// Подредбата на поставката отгоре: гнездата на инструментите (с изрезите за пръсти) в мащаб. Влачене мести
// инструмента, докосване го избира (за завъртане отдолу). Червените се застъпват с друг или стигат до ръба: сървърът
// ги проверява след всяко преместване (app/shelf.py, check_layout). x, y на сървъра са с y нагоре, а на екрана надолу.

type Pt = [number, number];

export function placedShape(shape: Pt[], s: ShelfSpot): Pt[] {
  const a = (s.turn * Math.PI) / 180;
  const c = Math.cos(a);
  const si = Math.sin(a);
  return shape.map(([x, y]) => [c * x - si * y + s.x, si * x + c * y + s.y]);
}

function inside([px, py]: Pt, poly: Pt[]) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

const round1 = (v: number) => Math.round(v * 10) / 10;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function Arrange({
  layout,
  spots,
  bad,
  selected,
  maxHeight,
  onSelect,
  onMove,
  onMoved,
}: {
  layout: ShelfLayout;
  spots: ShelfSpot[];
  bad: number[];
  selected: number | null;
  maxHeight: number;
  onSelect: (i: number | null) => void;
  onMove: (i: number, spot: ShelfSpot) => void;
  onMoved: () => void;
}) {
  const c = useColors();
  const [width, setWidth] = useState(0);
  const [PL, PW] = layout.size;
  const k = width > 0 ? Math.min(width / PL, maxHeight / PW) : 0;
  // Текущото състояние за жеста (PanResponder се създава веднъж).
  const live = useRef({ k, layout, spots, onSelect, onMove, onMoved });
  useLayoutEffect(() => {
    live.current = { k, layout, spots, onSelect, onMove, onMoved };
  });
  const drag = useRef<{ i: number; start: ShelfSpot; moved: boolean } | null>(null);
  const [responder, setResponder] = useState<PanResponderInstance | null>(null);

  useEffect(() => {
    setResponder(
      PanResponder.create({
        onStartShouldSetPanResponder: () => true,
        onMoveShouldSetPanResponder: () => true,
        onPanResponderTerminationRequest: () => false,
        onPanResponderGrant: (e) => {
          const { k: s, layout: lay, spots: now } = live.current;
          if (!s) return;
          const p: Pt = [e.nativeEvent.locationX / s, lay.size[1] - e.nativeEvent.locationY / s];
          let hit = -1;
          now.forEach((spot, i) => {
            if (inside(p, placedShape(lay.tools[i].shape, spot))) hit = i; // горният (последният нарисуван)
          });
          drag.current = hit >= 0 ? { i: hit, start: now[hit], moved: false } : null;
          live.current.onSelect(hit >= 0 ? hit : null);
        },
        onPanResponderMove: (_, g) => {
          const d = drag.current;
          const { k: s, layout: lay } = live.current;
          if (!d || !s) return;
          d.moved = true;
          live.current.onMove(d.i, {
            ...d.start,
            x: round1(clamp(d.start.x + g.dx / s, 0, lay.size[0])),
            y: round1(clamp(d.start.y - g.dy / s, 0, lay.size[1])),
          });
        },
        onPanResponderRelease: () => {
          if (drag.current?.moved) live.current.onMoved();
          drag.current = null;
        },
        onPanResponderTerminate: () => {
          if (drag.current?.moved) live.current.onMoved();
          drag.current = null;
        },
      }),
    );
  }, []);

  const edge = layout.edge * k;
  return (
    <View style={{ width: '100%' }} onLayout={(e) => setWidth(e.nativeEvent.layout.width)}>
      {k > 0 && (
        <View
          {...responder?.panHandlers}
          style={{ width: PL * k, height: PW * k, alignSelf: 'center' }}
          accessibilityLabel="Поставката: влачете инструментите, докоснете за избор"
        >
          <View pointerEvents="none">
            <Svg width={PL * k} height={PW * k}>
              <Rect x={0.5} y={0.5} width={PL * k - 1} height={PW * k - 1} rx={3 * k} fill={c.surface2} stroke={c.lineStrong} />
              <Rect x={edge} y={edge} width={PL * k - 2 * edge} height={PW * k - 2 * edge} fill="none" stroke={c.line} strokeDasharray="4 4" />
              {layout.tools.map((t, i) => {
                const pts = placedShape(t.shape, spots[i]);
                const isBad = bad.includes(i);
                const on = i === selected;
                const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length;
                const cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
                return [
                  <Polygon
                    key={`p${i}`}
                    points={pts.map(([x, y]) => `${x * k},${(PW - y) * k}`).join(' ')}
                    fill={isBad ? c.dangerSoft : on ? c.accentSoft : c.surface3}
                    stroke={isBad ? c.danger : on ? c.accent : c.text2}
                    strokeWidth={on || isBad ? 2 : 1}
                  />,
                  <SvgText
                    key={`t${i}`}
                    x={cx * k}
                    y={(PW - cy) * k + 5}
                    fontSize={14}
                    fontFamily={font.monoMedium}
                    fill={isBad ? c.danger : c.text}
                    textAnchor="middle"
                  >
                    {i + 1}
                  </SvgText>,
                ];
              })}
            </Svg>
          </View>
        </View>
      )}
    </View>
  );
}
