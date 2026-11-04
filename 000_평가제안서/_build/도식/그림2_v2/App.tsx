import { useCallback, useLayoutEffect, useRef, useState, type ReactNode, type Ref } from "react";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";

/*
 * 평가제안서 그림 2: 분석·정책 프레임워크 (재디자인 v2)
 * 글과 숫자는 _build/도식/프레임워크.html(2026-11-04 17:33판)과 같다. 바꾸지 않는다.
 * 여섯 단계를 하나의 노선(역 = 단계 표지)으로 잇는다:
 *   위 줄 왼→오(1 → 2~3 → 4), 오른쪽으로 내려와 아래 줄 오→왼(5 → 정책 → 평가),
 *   왼쪽 점선으로 올라가 다시 1단계(해마다 갱신).
 */

type StageId = "s1" | "s2" | "s3" | "s4" | "s5" | "s6";
type Stage = { id: StageId; tag: string; title: string; items?: ReactNode[]; policy?: boolean };

const Em = ({ children }: { children: ReactNode }) => <b className="font-bold text-fire">{children}</b>;

const TOP: Stage[] = [
  {
    id: "s1",
    tag: "1단계",
    title: "소방청 화재 자료 3종 결합",
    items: [
      <>주거화재 <Em>52,069건</Em>(2021~2025년)</>,
      <>공식 결합키 없이 기록값·날짜·수록 순서로 결합(결합률 100%, 99.996%)</>,
      <>지역 정보 41,516건(2021~2024년): 대전 1,142건, 유성구 242건</>,
    ],
  },
  {
    id: "s2",
    tag: "2~3단계",
    title: "번짐과 관련된 조건 찾기",
    items: [
      <>정보 시점 구분, 비슷한 화재끼리 비교, 지역 기록 점검</>,
      <>화재 전 건물 정보 중 구조·층수의 연관이 가장 뚜렷함(철근콘크리트계가 아닌 구조 OR <Em>1.76~3.08</Em>)</>,
      <>설비 기록은 비교 방법에 따라 부호가 바뀌어 효과 판단 불가</>,
    ],
  },
  {
    id: "s3",
    tag: "4단계",
    title: "건물 정보로 가려낸 정도",
    items: [
      <>유형 평균 → 건물 정보 → 발생 상황을 차례로 더한 모형</>,
      <>2024년 시험: 번진 화재의 <Em>47.7%</Em>가 위험 상위 20% 화재 안(유형 평균 39.3%)</>,
      <>정수 점수표(0~15점). 입력이 건물 유형 정보라 결과도 유형 단위</>,
      <>대전에서는 상위 20% 개선 미확인 → 7점 기준 같은 큰 구분으로만 씀</>,
    ],
  },
];

// 화면 왼쪽→오른쪽 순서. 흐름은 오른쪽(5단계)에서 왼쪽(평가·환류)으로 간다.
const BOTTOM: Stage[] = [
  {
    id: "s6",
    tag: "평가·환류",
    title: "과정 지표부터 본다",
    items: [
      <>시범: 대상 목록, 방문·동의 건수, 주택용소방시설 확인 가구</>,
      <>결과 지표: 도입 전 구의 7점 이상 유형과 비교(단계적 도입)</>,
      <>개선된 기록과 새 자료로 모형을 다시 보정</>,
    ],
  },
  { id: "s5", tag: "정책", title: "핵심 2 + 지원 2", policy: true },
  {
    id: "s4",
    tag: "5단계",
    title: "대전 근거, 유성구 시범",
    items: [
      <>점수표 7점 이상 유형: 대전 화재의 <Em>16%</Em>였지만 번진 화재의 <Em>40%</Em></>,
      <>유성구 화재 중 이 유형 10%, 철근콘크리트 다가구·아파트 79%</>,
      <>유성구 선도 시범 → 대전 5개 구로 확대</>,
    ],
  },
];

const POLICY = [
  { k: "핵심 ①", t: "고위험 유형 방문 점검", core: true },
  { k: "핵심 ②", t: "화재조사 기록 개선과 표준화", core: true },
  { k: "지원 ③", t: "다가구·아파트 공통 안내", core: false },
  { k: "지원 ④", t: "분석 시스템(조회 화면)", core: false },
];

const TIMING = [
  { name: "화재 전 정보", what: "구조·층수·주거유형·지하층", use: "→ 점검 대상 선정", tone: "leaf" },
  { name: "발생 상황", what: "발화요인·착화물·계절·시간대", use: "→ 안내 주제와 시기", tone: "sky" },
  { name: "대응 기록", what: "자동화재탐지설비·초기소화", use: "→ 근거에서 제외, 기록 개선", tone: "mute" },
] as const;

const NOTES = [
  "분모는 화재 건수",
  "결과는 '화재가 났을 때 번질 가능성'과의 연관이며 원인이 아님",
  "개별 건물이 아니라 유형 단위",
];

const TONE_TEXT = { leaf: "text-leaf", sky: "text-sky", mute: "text-mute" } as const;

/* ---------- 노선 위치 재기 ---------- */
const RAIL = 7; // 바깥 세로 노선이 지나는 x(노선 영역 기준)
type Box = { l: number; r: number; cy: number; h: number };
type Geo = {
  w: number;
  h: number;
  xl: number;
  xr: number;
  yt: number;
  yb: number;
  tag: Record<StageId, Box>;
  s1Bottom: number;
};

function useRoute() {
  const area = useRef<HTMLDivElement>(null);
  const tags = useRef<Partial<Record<StageId, HTMLSpanElement | null>>>({});
  const s1Body = useRef<HTMLUListElement>(null);
  const [geo, setGeo] = useState<Geo | null>(null);

  const measure = useCallback(() => {
    const a = area.current;
    if (!a || !s1Body.current) return;
    const ar = a.getBoundingClientRect();
    const out = {} as Record<StageId, Box>;
    for (const id of ["s1", "s2", "s3", "s4", "s5", "s6"] as StageId[]) {
      const el = tags.current[id];
      if (!el) return;
      const r = el.getBoundingClientRect();
      out[id] = { l: r.left - ar.left, r: r.right - ar.left, cy: (r.top + r.bottom) / 2 - ar.top, h: r.height };
    }
    setGeo({
      w: ar.width,
      h: ar.height,
      xl: RAIL,
      xr: ar.width - RAIL,
      yt: out.s1.cy,
      yb: out.s4.cy,
      tag: out,
      s1Bottom: s1Body.current.getBoundingClientRect().bottom - ar.top,
    });
  }, []);

  useLayoutEffect(() => {
    measure();
    document.fonts?.ready.then(measure);
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [measure]);

  return { area, tags, s1Body, geo };
}

/* 진행 방향 삼각형(노선 위). dir: r 오른쪽, l 왼쪽, d 아래, u 위 */
function Arrow({ x, y, dir, className }: { x: number; y: number; dir: "r" | "l" | "d" | "u"; className: string }) {
  const L = 10; // 길이
  const W = 5; // 반폭
  const pts = {
    r: [[x + L / 2, y], [x - L / 2, y - W], [x - L / 2, y + W]],
    l: [[x - L / 2, y], [x + L / 2, y - W], [x + L / 2, y + W]],
    d: [[x, y + L / 2], [x - W, y - L / 2], [x + W, y - L / 2]],
    u: [[x, y - L / 2], [x - W, y + L / 2], [x + W, y + L / 2]],
  }[dir];
  return <polygon points={pts.map((p) => p.join(",")).join(" ")} className={className} />;
}

function RouteSvg({ g }: { g: Geo }) {
  const { xl, xr, yt, yb, tag: t } = g;
  const R = 13;
  // 앞으로 가는 흐름(실선): 1단계 → … → 평가·환류
  const forward = [
    `M ${t.s1.r} ${yt}`,
    `H ${xr - R}`,
    `A ${R} ${R} 0 0 1 ${xr} ${yt + R}`,
    `V ${yb - R}`,
    `A ${R} ${R} 0 0 1 ${xr - R} ${yb}`,
    `H ${t.s6.r}`,
  ].join(" ");
  // 해마다 갱신(점선): 평가·환류 → 1단계
  const loop = [
    `M ${t.s6.l} ${yb}`,
    `H ${xl + R}`,
    `A ${R} ${R} 0 0 1 ${xl} ${yb - R}`,
    `V ${yt + R}`,
    `A ${R} ${R} 0 0 1 ${xl + R} ${yt}`,
    `H ${t.s1.l}`,
  ].join(" ");
  const mid = (a: number, b: number) => (a + b) / 2;
  const loopY = Math.min(Math.max(mid(yt, yb), g.s1Bottom + 18), yb - 22);
  return (
    <svg className="pointer-events-none absolute inset-0 z-0" width={g.w} height={g.h} aria-hidden="true">
      <path d={loop} fill="none" stroke="#2E75B6" strokeWidth={2.6} strokeDasharray="7 5" strokeLinecap="butt" />
      <path d={forward} fill="none" stroke="#1F3864" strokeWidth={3.2} strokeLinejoin="round" />
      <g className="fill-navy">
        <Arrow x={mid(t.s1.r, t.s2.l)} y={yt} dir="r" className="" />
        <Arrow x={mid(t.s2.r, t.s3.l)} y={yt} dir="r" className="" />
        <Arrow x={mid(t.s3.r, xr - R)} y={yt} dir="r" className="" />
        <Arrow x={xr} y={mid(yt, yb)} dir="d" className="" />
        <Arrow x={mid(t.s4.r, xr - R)} y={yb} dir="l" className="" />
        <Arrow x={mid(t.s5.r, t.s4.l)} y={yb} dir="l" className="" />
        <Arrow x={mid(t.s6.r, t.s5.l)} y={yb} dir="l" className="" />
      </g>
      <Arrow x={xl} y={loopY} dir="u" className="fill-sky" />
    </svg>
  );
}

/* ---------- 단계 블록 ---------- */
function StationTag({ stage, setRef }: { stage: Stage; setRef: (el: HTMLSpanElement | null) => void }) {
  return (
    <div>
      <span ref={setRef} className="relative z-10 inline-flex align-top">
      <Badge
        className={cn(
          "rounded-[3px] border-0 px-2 py-[4px] font-display text-[12.5px] font-bold leading-none tracking-normal text-white shadow-none ring-[4px] ring-white",
          stage.policy ? "bg-fire hover:bg-fire" : "bg-navy hover:bg-navy",
        )}
      >
        {stage.tag}
      </Badge>
      </span>
    </div>
  );
}

function Bullets({ items, bodyRef }: { items: ReactNode[]; bodyRef?: Ref<HTMLUListElement> }) {
  return (
    <ul ref={bodyRef} className="mt-[5px] space-y-[3px] text-[13px] leading-[1.48] text-ink">
      {items.map((it, i) => (
        <li
          key={i}
          className="relative pl-[11px] before:absolute before:left-0 before:top-[0.62em] before:h-[4px] before:w-[4px] before:bg-sky before:content-['']"
        >
          {it}
        </li>
      ))}
    </ul>
  );
}

function PolicyPanel() {
  return (
    <div className="mt-[6px] rounded-[5px] bg-navy px-[10px] py-[7px] text-white">
      {POLICY.map((p, i) => (
        <div key={p.k}>
          {i === 2 && <div className="my-[4px] h-px bg-white/25" />}
          <div className="flex items-baseline gap-[7px] py-[2px] text-[13px] leading-[1.45]">
            <span className={cn("shrink-0 font-display text-[12.5px] font-extrabold", p.core ? "text-fire-soft" : "text-sky-soft")}>
              {p.k}
            </span>
            <span className="font-medium">{p.t}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function StageBlock({
  stage,
  setTag,
  bodyRef,
}: {
  stage: Stage;
  setTag: (el: HTMLSpanElement | null) => void;
  bodyRef?: Ref<HTMLUListElement>;
}) {
  return (
    <section>
      <StationTag stage={stage} setRef={setTag} />
      <h2 className="mt-[8px] font-display text-[15.5px] font-extrabold leading-snug tracking-[-0.01em] text-navy">{stage.title}</h2>
      {stage.policy ? <PolicyPanel /> : <Bullets items={stage.items ?? []} bodyRef={bodyRef} />}
    </section>
  );
}

/* 발화 시점 표시(불꽃) */
function Flame() {
  return (
    <svg width="14" height="17" viewBox="0 0 14 17" aria-hidden="true">
      <path
        d="M7.2 0.6c0.6 2.4-0.4 3.7-1.6 5.1C4.3 7.2 2.6 8.9 2.6 11.3c0 2.9 2.1 5.1 4.6 5.1s4.6-2.1 4.6-4.9c0-1.9-0.9-3.2-1.8-4.2 0.1 1.2-0.3 2.2-1.1 2.7 0.4-3.2-0.7-6.6-1.7-9.4z"
        fill="#D9622B"
      />
      <path d="M7.1 9.4c-0.9 1-1.7 1.8-1.7 3.1 0 1.2 0.8 2.1 1.9 2.1s1.9-0.9 1.9-2c0-0.8-0.4-1.4-0.8-1.8 0 0.6-0.3 1-0.7 1.2 0.1-1-0.2-1.9-0.6-2.6z" fill="#FFFFFF" />
    </svg>
  );
}

function TimingStrip() {
  return (
    <section className="mt-[15px] px-[22px]">
      <h2 className="font-display text-[14px] font-extrabold text-navy">정보 시점별 쓰임</h2>
      <div className="relative mt-[8px] grid grid-cols-3">
        {TIMING.map((lane, i) => (
          <div key={lane.name} className="relative pr-[18px] pt-[11px]">
            {lane.tone === "mute" ? (
              <div className="absolute left-0 right-0 top-0 border-t-[3px] border-dashed border-mute" />
            ) : (
              <div className={cn("absolute left-0 right-0 top-0 h-[3px]", lane.tone === "leaf" ? "bg-leaf" : "bg-sky")} />
            )}
            {i > 0 && <div className="absolute left-0 top-[-5px] h-[13px] w-[2px] bg-white" />}
            {i === 1 && (
              <div className="absolute left-[-8px] top-[-17px] z-10 bg-white px-[1px]">
                <Flame />
              </div>
            )}
            <div className={cn("font-display text-[13.5px] font-extrabold", TONE_TEXT[lane.tone])}>{lane.name}</div>
            <div className="mt-[2px] text-[13px] leading-[1.45] text-ink">{lane.what}</div>
            <div className={cn("mt-[1px] text-[13px] font-bold leading-[1.45]", TONE_TEXT[lane.tone])}>{lane.use}</div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function App() {
  const { area, tags, s1Body, geo } = useRoute();
  const setTag = (id: StageId) => (el: HTMLSpanElement | null) => {
    tags.current[id] = el;
  };
  const loopY = geo ? Math.min(Math.max((geo.yt + geo.yb) / 2, geo.s1Bottom + 18), geo.yb - 22) : 0;

  return (
    <main className="w-[820px] bg-white px-[12px] pb-[10px] pt-[14px] font-body text-ink">
      <header className="px-[10px]">
        <h1 className="font-display text-[23px] font-extrabold leading-tight tracking-[-0.015em] text-navy">
          전국 자료로 찾고, 대전에서 살펴보고, 유성구에서 시작한다
        </h1>
        <p className="mt-[6px] text-[13.5px] leading-snug text-sub">
          비슷한 화재인데 왜 피해가 다른가 → 번짐과 관련된 조건을 찾고, 화재 전 정보로 점검 대상을 고르는 정책으로 연결
        </p>
      </header>

      <div ref={area} className="relative mt-[14px] px-[22px] pb-[2px]">
        {geo && <RouteSvg g={geo} />}
        <div className="relative z-[1] grid grid-cols-3 gap-x-[22px]">
          {TOP.map((s) => (
            <StageBlock key={s.id} stage={s} setTag={setTag(s.id)} bodyRef={s.id === "s1" ? s1Body : undefined} />
          ))}
        </div>
        <div className="relative z-[1] mt-[16px] grid grid-cols-3 gap-x-[22px]">
          {BOTTOM.map((s) => (
            <StageBlock key={s.id} stage={s} setTag={setTag(s.id)} />
          ))}
        </div>
        {geo && (
          <div
            className="absolute z-[1] font-display text-[13px] font-extrabold text-sky"
            style={{ left: geo.xl + 12, top: loopY, transform: "translateY(-50%)" }}
          >
            해마다 갱신
          </div>
        )}
      </div>

      <TimingStrip />

      <footer className="mt-[11px] flex items-center gap-[10px] px-[22px] text-[12px] leading-none text-sub">
        {NOTES.map((n, i) => (
          <span key={n} className="flex items-center gap-[10px]">
            {i > 0 && <Separator orientation="vertical" className="h-[11px] bg-hair" />}
            <span>{n}</span>
          </span>
        ))}
      </footer>
    </main>
  );
}
