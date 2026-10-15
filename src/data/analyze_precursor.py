"""Explore observed AWS changes during the 30 minutes before a reported strike.

The lightning time is supplied by the user, not inferred from the AWS files.
These comparisons describe candidate patterns only; they do not establish cause
or predictive value.
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parents[2]
VARIABLES = {
    "기온": ("기온(°C)", "°C"),
    "습도": ("습도(%)", "%"),
    "1분 강수량": ("1분 강수량(mm)", "mm"),
    "풍속": ("풍속(m/s)", "m/s"),
    "현지기압": ("현지기압(hPa)", "hPa"),
}
START_HOUR = 8
WINDOWS = ((0, 9), (10, 19), (20, 29))


def read_aws(path: Path, day: str) -> dict[datetime, dict[str, float]]:
    """Read an AWS CSV, accepting the UTF-8 and CP949 encodings used by KMA."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp949"):
        try:
            content = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"지원하지 않는 CSV 인코딩: {path}")

    from io import StringIO

    reader = csv.DictReader(StringIO(content))
    expected = {"지점", "지점명", "일시", *(column for column, _ in VARIABLES.values())}
    missing = expected - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: 필수 컬럼 누락: {', '.join(sorted(missing))}")

    result = {}
    for row in reader:
        when = datetime.strptime(row["일시"].strip(), "%Y-%m-%d %H:%M")
        if when.strftime("%Y-%m-%d") != day or when.hour != START_HOUR or when.minute >= 30:
            continue
        if row["지점"].strip() != "792" or row["지점명"].strip() != "표선":
            raise ValueError(f"{path}: 제주 표선(792)이 아닌 관측 기록: {when}")
        if when in result:
            raise ValueError(f"{path}: 중복 시각 {when}")
        try:
            result[when] = {
                label: float(row[column].strip())
                for label, (column, _) in VARIABLES.items()
            }
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"{path}: {when}의 숫자 값이 없거나 잘못됨") from exc

    first = datetime.strptime(f"{day} 08:00", "%Y-%m-%d %H:%M")
    missing_times = [first + timedelta(minutes=i) for i in range(30) if first + timedelta(minutes=i) not in result]
    if missing_times:
        raise ValueError(f"{path}: 분석 구간에 누락된 분 기록: {missing_times}")
    return result


def stats(values: list[float], previous_mean: float | None) -> dict[str, float | None]:
    current_mean = mean(values)
    return {
        "mean": current_mean,
        "min": min(values),
        "max": max(values),
        "start": values[0],
        "end": values[-1],
        "end_minus_start": values[-1] - values[0],
        "mean_minus_previous": None if previous_mean is None else current_mean - previous_mean,
        "range": max(values) - min(values),
        "max_minute_jump": max((abs(b - a) for a, b in zip(values, values[1:])), default=0.0),
    }


def resolution(values: list[float]) -> float:
    """Smallest observed nonzero step, used only as a descriptive tolerance."""
    ordered = sorted(set(values))
    steps = [b - a for a, b in zip(ordered, ordered[1:]) if b > a]
    return min(steps, default=0.0)


def activity(item: dict[str, float | None]) -> float:
    # Range captures fluctuations; previous-mean change captures a shift
    # between windows even when each individual window is flat.
    return max(item["range"], abs(item["end_minus_start"]), abs(item["mean_minus_previous"] or 0.0))


def category(strike: float, non_strike: float, step: float) -> str:
    tolerance = 1e-9
    if strike <= step + tolerance:
        return "변화 거의 없음"
    if strike > non_strike + step - tolerance:
        return "상대적으로 큰 변화 관찰"
    return "변화 관찰"


def pattern(values: list[float], window_means: list[float], step: float) -> str:
    value_range = max(values) - min(values)
    net = values[-1] - values[0]
    increasing = all(b >= a - 1e-9 for a, b in zip(window_means, window_means[1:]))
    decreasing = all(b <= a + 1e-9 for a, b in zip(window_means, window_means[1:]))
    if value_range <= step + 1e-9:
        return "뚜렷한 변화 없음"
    if abs(net) >= value_range / 2 and abs(net) > step + 1e-9:
        if net > 0 and increasing:
            return "구간 평균과 끝값 상승"
        if net < 0 and decreasing:
            return "구간 평균과 끝값 하락"
    return "분 단위 변동 또는 방향 혼재"


def rounded(value: float | None) -> str | float:
    return "" if value is None else round(value, 3)


def analyze(strike_path: Path, non_strike_path: Path, output: Path) -> list[dict]:
    days = {"strike": "2026-09-18", "non_strike": "2026-09-19"}
    data = {
        "strike": read_aws(strike_path, days["strike"]),
        "non_strike": read_aws(non_strike_path, days["non_strike"]),
    }
    rows = []
    summaries = []
    for variable, (_, unit) in VARIABLES.items():
        series = {}
        for group in data:
            first = datetime.strptime(days[group] + " 08:00", "%Y-%m-%d %H:%M")
            series[group] = [data[group][first + timedelta(minutes=i)][variable] for i in range(30)]
        step = resolution(series["strike"] + series["non_strike"])
        per_group = {group: [] for group in data}
        for low, high in WINDOWS:
            for group in data:
                previous_mean = per_group[group][-1]["mean"] if per_group[group] else None
                per_group[group].append(stats(series[group][low : high + 1], previous_mean))

        full = {group: stats(series[group], None) for group in data}
        full_activity = {group: activity(full[group]) for group in data}
        overall_category = category(full_activity["strike"], full_activity["non_strike"], step)
        strike_pattern = pattern(series["strike"], [s["mean"] for s in per_group["strike"]], step)
        non_strike_pattern = pattern(series["non_strike"], [s["mean"] for s in per_group["non_strike"]], step)
        summaries.append((variable, unit, full, overall_category, strike_pattern, non_strike_pattern))

        for index, (low, high) in enumerate(WINDOWS):
            strike, non_strike = per_group["strike"][index], per_group["non_strike"][index]
            row = {
                "variable": variable,
                "unit": unit,
                "window": f"08:{low:02d}~08:{high:02d}",
                "station": "제주 표선(792)",
                "strike_date": days["strike"],
                "non_strike_date": days["non_strike"],
                "samples_each": 10,
                "resolution": rounded(step),
            }
            for group, item in (("strike", strike), ("non_strike", non_strike)):
                for key, value in item.items():
                    row[f"{group}_{key}"] = rounded(value)
            row["strike_minus_non_strike_mean"] = rounded(strike["mean"] - non_strike["mean"])
            row["strike_activity"] = rounded(activity(strike))
            row["non_strike_activity"] = rounded(activity(non_strike))
            row["window_assessment"] = category(activity(strike), activity(non_strike), step)
            row["overall_30min_assessment"] = overall_category
            row["strike_30min_pattern"] = strike_pattern
            row["non_strike_30min_pattern"] = non_strike_pattern
            rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("낙뢰 전 30분 AWS 변화 탐색 (제주 표선 792: 발생일 2026-09-18, 미발생일 2026-09-19)")
    print("기준: 사용자 제공 첫 낙뢰 시각 약 08:30:37; 분석 자료는 08:00~08:29, 각 구간 10분")
    print("구간별 수치: 평균 / 최소~최대 / 종료-시작 / 직전 구간 평균 대비 변화 (각 변수 단위)")
    print("등급: 발생일 변화폭(구간 범위 또는 직전 평균 이동)이 관측 최소 간격 이하면 '변화 거의 없음',")
    print("      미발생일 변화폭보다 최소 간격 이상 크면 '상대적으로 큰 변화 관찰', 그 외는 '변화 관찰'")
    for variable, unit, full_stats, verdict, strike_pattern, non_strike_pattern in summaries:
        print(f"\n{variable} ({unit}) - {verdict}")
        for index, (low, high) in enumerate(WINDOWS):
            row = rows[list(VARIABLES).index(variable) * 3 + index]
            def display(group):
                shift = row[f"{group}_mean_minus_previous"]
                shift_text = "-" if shift == "" else f"{shift:+g}"
                return (f"{row[f'{group}_mean']:g} / "
                        f"{row[f'{group}_min']:g}~{row[f'{group}_max']:g} / "
                        f"{row[f'{group}_end_minus_start']:+g} / {shift_text}")
            print(f"  08:{low:02d}~08:{high:02d}  발생일 {display('strike')} | 미발생일 {display('non_strike')}  [{row['window_assessment']}]")
        strike, non_strike = full_stats["strike"], full_stats["non_strike"]
        print(f"  30분 변화폭 발생일 {strike['range']:.3g}, 미발생일 {non_strike['range']:.3g}; "
              f"순변화 발생일 {strike['end_minus_start']:+.3g}, 미발생일 {non_strike['end_minus_start']:+.3g}; "
              f"최대 1분 변화 발생일 {strike['max_minute_jump']:.3g}, 미발생일 {non_strike['max_minute_jump']:.3g}")
        print(f"  관찰 패턴: 발생일 {strike_pattern}; 미발생일 {non_strike_pattern}")
    print("\n해석: 위 등급은 전조 패턴 후보 탐색을 위한 기술적 비교입니다. 같은 지점의 두 날짜 자료만으로")
    print("낙뢰 원인·확정 전조·예측 성능을 판단할 수 없습니다.")
    print(f"저장: {output}")
    return rows


def absolute_minute_differences(values: list[float]) -> list[float]:
    return [abs(current - previous) for previous, current in zip(values, values[1:])]


def percentile_90(values: list[float]) -> float:
    """Linear-interpolated 90th percentile of the pooled 1-minute differences."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("90퍼센타일을 계산할 1분 차분이 없습니다")
    position = 0.9 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def maximum_run(values: list[float], rising: bool) -> int:
    """Count consecutive 1-minute steps, not the number of observations."""
    longest = current_run = 0
    for previous, current in zip(values, values[1:]):
        matches = current > previous if rising else current < previous
        current_run = current_run + 1 if matches else 0
        longest = max(longest, current_run)
    return longest


def detailed_metrics(values: list[float], threshold: float) -> dict:
    # A 10-observation window spans 9 elapsed minutes and has 9 internal diffs.
    differences = absolute_minute_differences(values)
    change = values[-1] - values[0]
    return {
        "change": change,
        "change_rate_per_min": change / (len(values) - 1),
        "range": max(values) - min(values),
        "std": pstdev(values),
        "consecutive_up": maximum_run(values, rising=True),
        "consecutive_down": maximum_run(values, rising=False),
        # When p90 is zero, an unchanged minute is not an abrupt change.
        "abrupt_change_count": sum(delta > 0 and delta >= threshold - 1e-10 for delta in differences),
        "moving_average_difference": mean(values[-5:]) - mean(values[:5]),
    }


def thirty_minute_metrics(values: list[float]) -> dict[str, float]:
    differences = absolute_minute_differences(values)
    return {
        "total_range": max(values) - min(values),
        "std": pstdev(values),
        "mean_abs_minute_change": mean(differences),
        "max_abs_minute_change": max(differences),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_v2(
    strike_path: Path, non_strike_path: Path, detail_output: Path, summary_output: Path
) -> tuple[list[dict], list[dict]]:
    days = {"strike": "2026-09-18", "non_strike": "2026-09-19"}
    source = {
        "strike": read_aws(strike_path, days["strike"]),
        "non_strike": read_aws(non_strike_path, days["non_strike"]),
    }
    series = {}
    for group in days:
        first = datetime.strptime(days[group] + " 08:00", "%Y-%m-%d %H:%M")
        series[group] = {
            variable: [source[group][first + timedelta(minutes=i)][variable] for i in range(30)]
            for variable in VARIABLES
        }

    thresholds = {
        variable: percentile_90(
            absolute_minute_differences(series["strike"][variable])
            + absolute_minute_differences(series["non_strike"][variable])
        )
        for variable in VARIABLES
    }
    composite_variables = ("기온", "습도", "풍속", "현지기압")
    multi_change = {}
    for group in days:
        flags = [0]  # 08:00 has no preceding sample within the analysis window.
        for minute in range(1, 30):
            simultaneous = sum(
                (delta := abs(series[group][variable][minute] - series[group][variable][minute - 1])) > 0
                and delta >= thresholds[variable] - 1e-10
                for variable in composite_variables
            )
            flags.append(int(simultaneous >= 2))
        multi_change[group] = flags

    detail_rows = []
    for group in days:
        for low, high in WINDOWS:
            flags = multi_change[group][low : high + 1]
            for variable, (_, unit) in VARIABLES.items():
                metrics = detailed_metrics(series[group][variable][low : high + 1], thresholds[variable])
                detail_rows.append({
                    "date": days[group],
                    "day_type": group,
                    "station": "제주 표선(792)",
                    "window": f"08:{low:02d}~08:{high:02d}",
                    "variable": variable,
                    "unit": unit,
                    "samples": 10,
                    "elapsed_minutes": 9,
                    "pooled_abs_diff_p90": rounded(thresholds[variable]),
                    "nonzero_change_required": 1,
                    **{key: rounded(value) for key, value in metrics.items()},
                    "multi_change_count": sum(flags),
                    # Minute 00 maps to the window start, e.g. 08:10 for 08:10~08:19.
                    **{f"multi_change_minute_{index:02d}": flag for index, flag in enumerate(flags)},
                    "multi_change_flags_10min": "".join(str(flag) for flag in flags),
                    "multi_change_times": ";".join(
                        f"08:{low + index:02d}" for index, flag in enumerate(flags) if flag
                    ),
                })

    summary_rows = []
    metric_names = (
        "total_range", "std", "mean_abs_minute_change", "max_abs_minute_change"
    )
    for variable, (_, unit) in VARIABLES.items():
        values = {
            group: thirty_minute_metrics(series[group][variable]) for group in days
        }
        greater = [name for name in metric_names if values["strike"][name] > values["non_strike"][name] + 1e-10]
        similar_or_less = [name for name in metric_names if name not in greater]
        if all(values["strike"][name] == 0 and values["non_strike"][name] == 0 for name in metric_names):
            review = "관찰된 변화 없음 - 추가 검토 필요"
        elif (values["strike"]["mean_abs_minute_change"] > values["non_strike"]["mean_abs_minute_change"] + 1e-10
              and values["strike"]["max_abs_minute_change"] > values["non_strike"]["max_abs_minute_change"] + 1e-10):
            review = "전조 패턴 후보 - 추가 검토 필요"
        else:
            review = "관찰된 변화 - 미발생일과 유사해 구분력 낮음, 추가 검토 필요"
        row = {
            "station": "제주 표선(792)",
            "variable": variable,
            "unit": unit,
            "strike_date": days["strike"],
            "non_strike_date": days["non_strike"],
            "samples_each": 30,
            "pooled_abs_diff_p90": rounded(thresholds[variable]),
            "nonzero_change_required": 1,
        }
        for name in metric_names:
            row[f"strike_{name}"] = rounded(values["strike"][name])
            row[f"non_strike_{name}"] = rounded(values["non_strike"][name])
            row[f"strike_minus_non_strike_{name}"] = rounded(
                values["strike"][name] - values["non_strike"][name]
            )
        row.update({
            "strike_greater_metrics": ";".join(greater),
            "similar_or_non_strike_greater_metrics": ";".join(similar_or_less),
            "strike_multi_change_count": sum(multi_change["strike"]),
            "non_strike_multi_change_count": sum(multi_change["non_strike"]),
            "strike_multi_change_times": ";".join(
                f"08:{minute:02d}" for minute, flag in enumerate(multi_change["strike"]) if flag
            ),
            "non_strike_multi_change_times": ";".join(
                f"08:{minute:02d}" for minute, flag in enumerate(multi_change["non_strike"]) if flag
            ),
            "interpretation": review,
        })
        summary_rows.append(row)

    write_csv(detail_output, detail_rows)
    write_csv(summary_output, summary_rows)

    labels = {
        "total_range": "총 변동폭", "std": "표준편차",
        "mean_abs_minute_change": "평균 절대 1분 변화량",
        "max_abs_minute_change": "최대 1분 변화량",
    }
    print("제주 표선(792) 2차 탐색 분석: 발생일 2026-09-18 vs 미발생일 2026-09-19, 08:00~08:29")
    print("표준편차=모집단 기준; 10분 change_rate=종료-시작 / 실제 9분")
    print("90퍼센타일=두 날짜의 29+29개 절대 1분 차분을 합쳐 선형 보간; 구간 급변 횟수는 내부 9개 차분")
    print("급변 횟수와 복합 변화는 |차분|>0 이면서 공통 90퍼센타일 이상일 때만 셉니다.")
    for row in summary_rows:
        print(f"\n{row['variable']} ({row['unit']}), 공통 90퍼센타일={row['pooled_abs_diff_p90']:g}")
        for name in metric_names:
            strike = row[f"strike_{name}"]
            non_strike = row[f"non_strike_{name}"]
            greater_day = "발생일" if strike > non_strike + 1e-10 else ("미발생일" if non_strike > strike + 1e-10 else "동일")
            print(f"  {labels[name]}: 발생일 {strike:g}, 미발생일 {non_strike:g} [{greater_day}]")
        print(f"  해석: {row['interpretation']}")
    print("\n복합 변화(4변수 중 2개 이상 동시 급변): "
          f"발생일 {sum(multi_change['strike'])}회 ({summary_rows[0]['strike_multi_change_times'] or '없음'}), "
          f"미발생일 {sum(multi_change['non_strike'])}회 ({summary_rows[0]['non_strike_multi_change_times'] or '없음'})")
    zero_thresholds = [variable for variable in composite_variables if thresholds[variable] <= 1e-10]
    if zero_thresholds:
        print("주의: 공통 임계값이 0이면 모든 비영(非零) 변화가 횟수에 포함되어 급변의 구분력이 낮습니다: " + ", ".join(zero_thresholds))
    if thresholds["1분 강수량"] <= 1e-10:
        print("주의: 강수량 임계값은 0이며 실제 강수가 없어 급변 횟수는 0입니다.")
    candidates = [row["variable"] for row in summary_rows if row["interpretation"].startswith("전조 패턴 후보")]
    print("추가 검토할 전조 패턴 후보: " + (", ".join(candidates) if candidates else "현재 기준으로 없음"))
    print("후보 표시는 평균·최대 절대 1분 변화량이 모두 발생일에서 더 클 때 적용한 탐색용 기준입니다.")
    print("후보 판단: 발생일 우세 지표라도 미발생일에 비슷한 패턴이 있으면 구분력이 낮습니다.")
    print("두 날짜만으로 낙뢰 전조 확정, 통계적 유의성 또는 인과관계를 주장하지 않습니다.")
    print(f"상세 저장: {detail_output}\n요약 저장: {summary_output}")
    return detail_rows, summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strike", type=Path, default=ROOT / "data/raw/제주도 낙뢰발생.csv")
    parser.add_argument("--non-strike", type=Path, default=ROOT / "data/raw/제주도 낙뢰미발생.csv")
    parser.add_argument("--v1", action="store_true", help="기존 1차 분석 실행")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/precursor_analysis.csv", help="1차 분석 결과 경로")
    parser.add_argument("--detail-output", type=Path, default=ROOT / "data/processed/precursor_analysis_v2.csv")
    parser.add_argument("--summary-output", type=Path, default=ROOT / "data/processed/precursor_summary_v2.csv")
    args = parser.parse_args()
    if args.v1:
        analyze(args.strike, args.non_strike, args.output)
    else:
        analyze_v2(args.strike, args.non_strike, args.detail_output, args.summary_output)


if __name__ == "__main__":
    main()
