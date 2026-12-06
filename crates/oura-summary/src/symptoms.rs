//! Symptom signs — the "something is brewing" readout, without a model.
//!
//! The app already has one of these: `IllnessModel.swift` runs Oura's own
//! `illness_detection` `.ptl` and emits NO / MINOR / MAJOR signs. It needs the model
//! file, which means the torch build, which means most builds show nothing. This is the
//! model-free version, over the same four biomarkers that model consumes:
//!
//! | biomarker | direction that suggests something |
//! |---|---|
//! | skin temperature deviation | up (and a sharp drop is also abnormal) |
//! | lowest resting HR | up |
//! | HRV | down |
//! | respiratory rate | up |
//!
//! Those four are not arbitrary — an elevated night-time respiratory rate and resting
//! HR alongside suppressed HRV is the pattern the COVID-era wearable studies keyed on
//! (Mishra et al., *Nat Biomed Eng* 2020; Radin et al., *Lancet Digit Health* 2020;
//! Natarajan et al., *NPJ Digit Med* 2020), and it is the same quartet Oura's own
//! Symptom Radar reports.
//!
//! ## Against your own baseline, robustly
//!
//! A population range is useless here: what matters is a change from *your* normal. The
//! baseline is the median and MAD of your recent nights, excluding the night being
//! judged, so a fever cannot quietly raise the bar it is measured against. MAD rather
//! than standard deviation because a couple of bad nights in a short history would
//! inflate an SD enough to hide the very deviation we are looking for.
//!
//! ## Three ways a night can stand out
//!
//! 1. **Signals far off on their own**: one beyond `STRONG_Z`, or two beyond
//!    `DEVIATION_Z`. One signal merely past `DEVIATION_Z` is no longer a sign by itself:
//!    with four signals that happens on about one ordinary night in five.
//! 2. **Several signals a little off together** (`combined`): an ordinary cold moves each
//!    biomarker by one to two robust SD, which no single-signal threshold catches, but
//!    all four leaning the same way on one night is rare.
//! 3. **A smaller lean that lasts** (`nightsElevated`): two nights running at a level
//!    one night alone would not be judged on.
//!
//! The baseline is the wearer's recent main sleeps, minus the last two days (so the
//! nights an illness was coming on do not set the bar) and minus recent nights that
//! were themselves flagged (so a five-night illness is not measured against itself).
//!
//! This is a wellness signal over four noisy numbers, not a diagnosis; short baselines
//! make it noisier still, which is why it stays silent below [`MIN_BASELINE_NIGHTS`].

use serde_json::{json, Value};

/// Nights of history required before any judgement is offered.
pub const MIN_BASELINE_NIGHTS: usize = 7;

/// Robust z beyond which a biomarker counts as deviating. ~2 robust SD: rare enough on
/// a normal night not to cry wolf every week.
const DEVIATION_Z: f64 = 2.0;
/// Robust z at which a single biomarker is severe enough to carry a MAJOR on its own
/// once anything else is also off.
const STRONG_Z: f64 = 3.0;

/// The baseline is at most this many nights, from at most this many days back, so a
/// season's drift or a long-gone month does not widen what counts as normal.
const BASELINE_NIGHTS: usize = 30;
const BASELINE_DAYS: i64 = 60;
/// Nights this close to the judged one never set its baseline: an illness usually
/// leans on the numbers for a day or two before it shows.
const BASELINE_LAG_DAYS: i64 = 2;
/// Flagged nights stay out of the baseline for this long, then count as history again
/// (so a real, lasting change becomes the new normal instead of an endless alarm).
const FLAG_MEMORY_DAYS: i64 = 14;

/// Combined score (see [`combined_score`]) at which the signals together count as a
/// minor sign, a major sign, and the lower level that counts once it has lasted.
/// With nothing going on the score sits near 0.8 with a spread of about 0.6.
const COMBINED_MINOR: f64 = 2.5;
const COMBINED_MAJOR: f64 = 4.0;
const COMBINED_SUSTAINED: f64 = 2.0;
/// Tonight's score that makes a major sign when the night before was already a minor one.
const COMBINED_RUN_MAJOR: f64 = 3.0;
/// Two judged nights further apart than this are not "running".
const RUN_GAP_DAYS: i64 = 2;

/// One night's four biomarkers. `None` where the night lacked that stream.
#[derive(Default, Clone, Copy)]
pub struct NightBiomarkers {
    pub skin_temp: Option<f64>,
    pub lowest_hr: Option<f64>,
    pub hrv_ms: Option<f64>,
    pub breath_rate: Option<f64>,
}

/// A main sleep, as the caller knows it: its wake date, that date as a day number
/// (any epoch; only differences are used) and its biomarkers.
#[derive(Clone)]
pub struct SymptomNight {
    pub date: String,
    pub day: i64,
    pub marks: NightBiomarkers,
    /// Readings no rule looks at, already rounded by the caller. They ride along into
    /// `history` so candidate signals can be replayed against known illnesses: mean
    /// heart rate (bpm), the warm end of the night's skin temperature (°C) and hours
    /// in bed.
    pub hr_mean: Option<f64>,
    pub skin_temp_high: Option<f64>,
    pub in_bed_h: f64,
}

struct MarkerSpec {
    key: &'static str,
    label: &'static str,
    /// true when a HIGH value is the worrying direction
    high_is_bad: bool,
    /// Report the value as a change from baseline rather than as an absolute. Skin
    /// temperature only means something as a deviation — 34.9 °C is a number, "+0.6 °C
    /// above your normal" is a signal — and it is what the card labels it.
    as_deviation: bool,
    /// The least night-to-night spread this signal is credited with. Resting HR and HRV
    /// arrive as whole numbers, so a steady sleeper's MAD is often exactly zero; without
    /// a floor that either drops the signal or makes one beat a five-sigma event.
    sd_floor: f64,
    get: fn(&NightBiomarkers) -> Option<f64>,
}

const MARKERS: [MarkerSpec; 4] = [
    MarkerSpec {
        key: "TemperatureDeviation",
        label: "skin temperature",
        high_is_bad: true,
        as_deviation: true,
        sd_floor: 0.1,
        get: |n| n.skin_temp,
    },
    MarkerSpec {
        key: "LowestHeartRate",
        label: "resting heart rate",
        high_is_bad: true,
        as_deviation: false,
        sd_floor: 1.5,
        get: |n| n.lowest_hr,
    },
    MarkerSpec {
        key: "AverageHrv",
        label: "HRV",
        high_is_bad: false,
        as_deviation: false,
        sd_floor: 3.0,
        get: |n| n.hrv_ms,
    },
    MarkerSpec {
        key: "AverageBreath",
        label: "respiratory rate",
        high_is_bad: true,
        as_deviation: false,
        sd_floor: 0.3,
        get: |n| n.breath_rate,
    },
];

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    })
}

/// Median absolute deviation, scaled to be comparable with a standard deviation on
/// normally-distributed data (the 1.4826 factor). Zero when most nights are identical.
fn robust_sd(values: &[f64], center: f64) -> f64 {
    let mut deviations: Vec<f64> = values.iter().map(|v| (v - center).abs()).collect();
    median(&mut deviations).unwrap_or(0.0) * 1.4826
}

/// A signal's usual level and spread over the baseline nights; `None` when too few of
/// them carry it.
fn usual(spec: &MarkerSpec, baseline: &[NightBiomarkers]) -> Option<(f64, f64)> {
    let mut values: Vec<f64> = baseline.iter().filter_map(|n| (spec.get)(n)).collect();
    if values.len() < MIN_BASELINE_NIGHTS {
        return None;
    }
    let center = median(&mut values)?;
    Some((center, robust_sd(&values, center).max(spec.sd_floor)))
}

/// How far each signal sits from usual, positive in the worrying direction; `None`
/// where the night or the baseline lacks it. Indexed like [`MARKERS`].
fn bad_zs(night: &NightBiomarkers, usuals: &[Option<(f64, f64)>; 4]) -> [Option<f64>; 4] {
    let mut out = [None; 4];
    for (i, spec) in MARKERS.iter().enumerate() {
        if let (Some(value), Some((center, sd))) = ((spec.get)(night), usuals[i]) {
            let z = (value - center) / sd;
            out[i] = Some(if spec.high_is_bad { z } else { -z });
        }
    }
    out
}

/// All the signals as one number: the worrying-direction deviations added up and scaled
/// by √k so the bar does not move with how many signals a night has. A good reading
/// (HRV up, say) counts as zero rather than cancelling a bad one, and one wild reading
/// is capped so it cannot stand in for agreement. `None` with fewer than two signals:
/// "together" needs company.
fn combined_score(zs: &[Option<f64>; 4]) -> Option<f64> {
    let present: Vec<f64> = zs.iter().flatten().map(|z| z.clamp(0.0, 4.0)).collect();
    (present.len() >= 2).then(|| present.iter().sum::<f64>() / (present.len() as f64).sqrt())
}

/// The baseline for `nights[i]`: earlier nights inside the window, skipping the last
/// couple of days and recently flagged nights. Falls back to every earlier night in the
/// window while history is too short to be that choosy.
fn baseline_for(nights: &[SymptomNight], decisions: &[u8], i: usize) -> Vec<NightBiomarkers> {
    let day = nights[i].day;
    let in_window = |j: &usize| day - nights[*j].day <= BASELINE_DAYS;
    let mut picked: Vec<usize> = (0..i)
        .rev()
        .filter(in_window)
        .filter(|&j| {
            let age = day - nights[j].day;
            age > BASELINE_LAG_DAYS && !(decisions[j] > 0 && age <= FLAG_MEMORY_DAYS)
        })
        .take(BASELINE_NIGHTS)
        .collect();
    if picked.len() < MIN_BASELINE_NIGHTS {
        picked = (0..i)
            .rev()
            .filter(in_window)
            .take(BASELINE_NIGHTS)
            .collect();
    }
    picked.into_iter().map(|j| nights[j].marks).collect()
}

/// Judge `nights[i]`, given the decisions already made for the nights before it.
fn judge(nights: &[SymptomNight], decisions: &[u8], i: usize) -> Value {
    let tonight = &nights[i];
    let baseline = baseline_for(nights, decisions, i);
    let mut usuals = [None; 4];
    for (k, spec) in MARKERS.iter().enumerate() {
        usuals[k] = usual(spec, &baseline);
    }
    let zs = bad_zs(&tonight.marks, &usuals);
    if zs.iter().all(Option::is_none) {
        return json!({
            "available": false,
            "status": if baseline.len() < MIN_BASELINE_NIGHTS { "MISSING_SLEEP_DATA" } else { "MISSING_LAST_NIGHT_SLEEP" },
            "trafficLight": "",
            "score": 0.0,
            "decision": 0,
            "date": tonight.date,
            "daysWithData": baseline.len(),
            "biomarkers": [],
            "basis": "deviation from your own baseline",
        });
    }

    let mut biomarkers = Vec::new();
    let mut flags = 0;
    let mut strong = 0;
    let mut worst_z: f64 = 0.0;
    for (k, spec) in MARKERS.iter().enumerate() {
        let (Some(bad_z), Some((center, sd)), Some(value)) =
            (zs[k], usuals[k], (spec.get)(&tonight.marks))
        else {
            continue;
        };
        let deviating = bad_z >= DEVIATION_Z;
        if deviating {
            flags += 1;
            if bad_z >= STRONG_Z {
                strong += 1;
            }
        }
        worst_z = worst_z.max(bad_z);
        let origin = if spec.as_deviation { center } else { 0.0 };
        biomarkers.push(json!({
            "type": spec.key,
            "label": spec.label,
            "value": ((value - origin) * 100.0).round() / 100.0,
            // the band a normal night for you falls in
            "lower": ((center - origin - DEVIATION_Z * sd) * 100.0).round() / 100.0,
            "upper": ((center - origin + DEVIATION_Z * sd) * 100.0).round() / 100.0,
            "indicatesSymptoms": deviating,
            "reason": if !deviating {
                Value::Null
            } else if value > center {
                json!("ELEVATED")
            } else {
                json!("DECREASED")
            },
            "z": (bad_z * 10.0).round() / 10.0,
        }));
    }

    // The nights leading up to this one, measured against the same baseline: how long
    // the signals have leaned the same way, and how far on the night before.
    let combined = combined_score(&zs);
    let mut nights_elevated = 0;
    let mut previous_combined = None;
    if combined.is_some_and(|c| c >= COMBINED_SUSTAINED) {
        nights_elevated = 1;
        let mut j = i;
        while j > 0 && nights[j].day - nights[j - 1].day <= RUN_GAP_DAYS {
            j -= 1;
            let earlier = combined_score(&bad_zs(&nights[j].marks, &usuals));
            if j + 1 == i {
                previous_combined = earlier;
            }
            if !earlier.is_some_and(|c| c >= COMBINED_SUSTAINED) {
                break;
            }
            nights_elevated += 1;
        }
    }

    // One signal a little past its band is usually a late meal, a hard session, or a
    // warm room, and with four signals it happens most weeks: it takes a strong one, or
    // two, to count. Two with a strong one, or three, is the classic pattern.
    let by_signal = if flags >= 3 || (flags >= 2 && strong >= 1) {
        2
    } else if flags >= 2 || strong >= 1 {
        1
    } else {
        0
    };
    let c = combined.unwrap_or(0.0);
    let by_combined = if c >= COMBINED_MAJOR {
        2
    } else if c >= COMBINED_MINOR {
        1
    } else {
        0
    };
    let by_run =
        if c >= COMBINED_RUN_MAJOR && previous_combined.is_some_and(|p| p >= COMBINED_MINOR) {
            2
        } else if nights_elevated >= 2 {
            1
        } else {
            0
        };
    let decision = by_signal.max(by_combined).max(by_run);
    // What carried the verdict, for the card's one sentence.
    let pattern = if decision == 0 {
        Value::Null
    } else if by_signal == decision {
        json!("signals")
    } else if by_combined == decision {
        json!("together")
    } else {
        json!("sustained")
    };
    let status = ["NO_SIGNS", "MINOR_SIGNS", "MAJOR_SIGNS"][decision as usize];

    json!({
        "available": true,
        "status": status,
        "trafficLight": status,
        // 0..1, how far the worst biomarker has travelled toward the strong threshold
        "score": ((worst_z.max(0.0) / STRONG_Z).min(1.0) * 100.0).round() / 100.0,
        "decision": decision,
        "date": tonight.date,
        "daysWithData": baseline.len(),
        "biomarkers": biomarkers,
        "combined": combined.map(|c| (c * 10.0).round() / 10.0),
        "nightsElevated": nights_elevated,
        "pattern": pattern,
        "basis": "deviation from your own baseline",
    })
}

/// Symptom signs for the newest of `nights` (main sleeps from one ring, oldest first).
///
/// The JSON keeps the shape the torch `IllnessResult` uses, so the existing card renders
/// either source unchanged: `{available, status, trafficLight, score, decision,
/// daysWithData, biomarkers[]}`. On top of that: `combined`, `nightsElevated`, `pattern`
/// ("signals", "together" or "sustained") and `history`: every night that was judged,
/// oldest first and the newest included, with its verdict and the readings it was
/// judged on (`{date, available, decision, combined, skinTemp, lowestHr, hrvMs,
/// breathRate}`). A client can show what was said on the nights before, and the
/// readings are enough to replay the check away from the ring database. Each entry
/// also carries `hrMean`, `skinTempHigh` and `inBedH`, which no rule here reads.
pub fn symptom_report(nights: &[SymptomNight]) -> Value {
    // Every night is judged in order: which earlier nights were flagged decides what a
    // later night's baseline leaves out.
    let mut decisions: Vec<u8> = Vec::with_capacity(nights.len());
    let mut history = Vec::new();
    let mut newest = Value::Null;
    for i in 0..nights.len() {
        let verdict = judge(nights, &decisions, i);
        decisions.push(verdict["decision"].as_u64().unwrap_or(0) as u8);
        let marks = &nights[i].marks;
        let round2 = |v: Option<f64>| v.map(|x| (x * 100.0).round() / 100.0);
        history.push(json!({
            "date": verdict["date"],
            "available": verdict["available"],
            "decision": verdict["decision"],
            "combined": verdict["combined"],
            "skinTemp": round2(marks.skin_temp),
            "lowestHr": round2(marks.lowest_hr),
            "hrvMs": round2(marks.hrv_ms),
            "breathRate": round2(marks.breath_rate),
            // Not judged: candidate signals, exported for replay.
            "hrMean": nights[i].hr_mean,
            "skinTempHigh": nights[i].skin_temp_high,
            "inBedH": nights[i].in_bed_h,
        }));
        newest = verdict;
    }
    if let Some(map) = newest.as_object_mut() {
        map.insert("history".into(), Value::Array(history));
    }
    newest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn night(day: i64, marks: NightBiomarkers) -> SymptomNight {
        SymptomNight {
            date: format!("day-{day}"),
            day,
            marks,
            hr_mean: None,
            skin_temp_high: None,
            in_bed_h: 8.0,
        }
    }

    /// Ordinary nights: each signal wanders over five levels around its usual, out of
    /// step with the others, so no night has them all leaning one way.
    /// Spreads (robust SD): temp 0.148, HR 1.5 (floor), HRV 4.4, breath 0.3.
    fn steady(n: usize) -> Vec<SymptomNight> {
        const WOBBLE: [f64; 5] = [0.0, 1.0, -0.5, -1.0, 0.5];
        (0..n)
            .map(|i| {
                night(
                    i as i64,
                    NightBiomarkers {
                        skin_temp: Some(35.0 + 0.2 * WOBBLE[i % 5]),
                        lowest_hr: Some(50.0 + 2.0 * WOBBLE[(i + 1) % 5]),
                        hrv_ms: Some(60.0 + 6.0 * WOBBLE[(i + 2) % 5]),
                        breath_rate: Some(15.0 + 0.4 * WOBBLE[(i + 3) % 5]),
                    },
                )
            })
            .collect()
    }

    #[test]
    fn ordinary_nights_stay_quiet_night_after_night() {
        let v = symptom_report(&steady(60));
        for h in v["history"].as_array().unwrap() {
            assert_eq!(h["decision"], 0, "{v}");
        }
    }

    /// `steady(n)` followed by one more night with these biomarkers.
    fn then(n: usize, marks: NightBiomarkers) -> Value {
        let mut nights = steady(n);
        nights.push(night(n as i64, marks));
        symptom_report(&nights)
    }

    const USUAL: NightBiomarkers = NightBiomarkers {
        skin_temp: Some(35.0),
        lowest_hr: Some(50.0),
        hrv_ms: Some(60.0),
        breath_rate: Some(15.0),
    };

    fn marker<'a>(v: &'a Value, key: &str) -> &'a Value {
        v["biomarkers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["type"] == key)
            .unwrap()
    }

    #[test]
    fn says_nothing_without_enough_history() {
        let v = symptom_report(&steady(4));
        assert_eq!(v["available"], false);
        assert_eq!(v["status"], "MISSING_SLEEP_DATA");
        assert_eq!(symptom_report(&[]), Value::Null);
    }

    #[test]
    fn a_normal_night_is_quiet() {
        let v = then(14, USUAL);
        assert_eq!(v["status"], "NO_SIGNS", "{v}");
        assert_eq!(v["decision"], 0);
        assert_eq!(v["pattern"], Value::Null);
    }

    #[test]
    fn one_biomarker_off_is_only_a_minor_sign() {
        let v = then(
            14,
            NightBiomarkers {
                skin_temp: Some(36.2),
                ..USUAL
            },
        );
        assert_eq!(v["status"], "MINOR_SIGNS", "{v}");
        assert_eq!(v["pattern"], "signals");
    }

    #[test]
    fn the_classic_pattern_is_a_major_sign() {
        // fever, tachycardia, suppressed HRV, fast breathing — all at once
        let v = then(
            14,
            NightBiomarkers {
                skin_temp: Some(36.5),
                lowest_hr: Some(62.0),
                hrv_ms: Some(38.0),
                breath_rate: Some(18.0),
            },
        );
        assert_eq!(v["status"], "MAJOR_SIGNS", "{v}");
        let flagged = v["biomarkers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|b| b["indicatesSymptoms"] == true)
            .count();
        assert_eq!(flagged, 4, "{v}");
        // HRV must be flagged for falling, not rising
        assert_eq!(marker(&v, "AverageHrv")["reason"], "DECREASED");
    }

    /// The baseline must exclude tonight, or a sustained fever slowly becomes "normal".
    #[test]
    fn tonight_does_not_set_its_own_baseline() {
        let v = then(
            14,
            NightBiomarkers {
                skin_temp: Some(36.5),
                ..USUAL
            },
        );
        let temp = marker(&v, "TemperatureDeviation");
        assert_eq!(temp["indicatesSymptoms"], true, "{v}");
        // reported as a change from baseline, so the band straddles zero
        assert!(
            temp["upper"].as_f64().unwrap() < 1.0,
            "baseline must ignore tonight: {v}"
        );
        assert!(
            temp["value"].as_f64().unwrap() > 1.0,
            "should read as +1.5 C, not 36.5: {v}"
        );
    }

    /// The cold no single-signal rule sees: every signal about 1.5 robust SD off.
    fn mild() -> NightBiomarkers {
        NightBiomarkers {
            skin_temp: Some(35.22),
            lowest_hr: Some(52.3),
            hrv_ms: Some(53.3),
            breath_rate: Some(15.45),
        }
    }

    #[test]
    fn several_signals_a_little_off_together_is_a_sign() {
        let v = then(20, mild());
        assert_eq!(v["status"], "MINOR_SIGNS", "{v}");
        assert_eq!(v["pattern"], "together");
        let flagged = v["biomarkers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|b| b["indicatesSymptoms"] == true)
            .count();
        assert_eq!(flagged, 0, "no signal is off on its own: {v}");
        assert!(v["combined"].as_f64().unwrap() >= COMBINED_MINOR, "{v}");
    }

    #[test]
    fn a_good_reading_does_not_cancel_a_bad_one() {
        // Skin temperature well down and HRV well up alongside two mildly bad signals.
        let v = then(
            20,
            NightBiomarkers {
                skin_temp: Some(34.0),
                hrv_ms: Some(90.0),
                ..mild()
            },
        );
        assert_eq!(
            v["combined"], 1.5,
            "two signals at 1.5, the good two counted as zero: {v}"
        );
    }

    /// Two days coming on, then three days ill, none of it dramatic on any one night.
    #[test]
    fn an_illness_that_builds_is_seen_and_does_not_become_the_baseline() {
        let mut nights = steady(30);
        let lean = NightBiomarkers {
            skin_temp: Some(35.16),
            lowest_hr: Some(51.7),
            hrv_ms: Some(55.0),
            breath_rate: Some(15.33),
        };
        for d in 30..32 {
            nights.push(night(d, lean));
        }
        for d in 32..35 {
            nights.push(night(d, mild()));
        }
        let first = symptom_report(&nights[..31]);
        assert_eq!(
            first["status"], "NO_SIGNS",
            "one mild night alone stays quiet: {first}"
        );
        let second = symptom_report(&nights[..32]);
        assert_eq!(second["status"], "MINOR_SIGNS", "{second}");
        assert_eq!(second["pattern"], "sustained");
        assert_eq!(second["nightsElevated"], 2);

        let last = symptom_report(&nights);
        assert_eq!(last["status"], "MAJOR_SIGNS", "{last}");
        assert_eq!(last["nightsElevated"], 5);
        // The ill nights did not move what counts as usual.
        assert_eq!(marker(&last, "LowestHeartRate")["upper"], 53.0);
        let history: Vec<u64> = last["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["decision"].as_u64().unwrap())
            .collect();
        assert_eq!(history.len(), nights.len(), "every judged night is listed");
        assert_eq!(history[history.len() - 5..], [0, 1, 1, 2, 2], "{last}");
        let newest = &last["history"][history.len() - 1];
        assert_eq!(newest["date"], last["date"]);
        // The readings each night was judged on travel with its verdict.
        assert_eq!(newest["skinTemp"], 35.22);
        assert_eq!(newest["lowestHr"], 52.3);
        assert_eq!(newest["hrvMs"], 53.3);
        assert_eq!(newest["breathRate"], 15.45);
        // So do the readings that are only exported.
        assert_eq!(newest["hrMean"], Value::Null);
        assert_eq!(newest["skinTempHigh"], Value::Null);
        assert_eq!(newest["inBedH"], 8.0);
        assert_eq!(last["history"][0]["available"], false, "too early to judge: {last}");
    }

    /// `hrMean`, `skinTempHigh` and `inBedH` are listed but never judged.
    #[test]
    fn exported_readings_do_not_change_the_verdict() {
        let mut nights = steady(20);
        nights.push(night(20, mild()));
        let plain = symptom_report(&nights);
        for n in &mut nights {
            n.hr_mean = Some(71.3);
            n.skin_temp_high = Some(36.42);
            n.in_bed_h = 11.5;
        }
        let mut loaded = symptom_report(&nights);
        let newest = &loaded["history"][20];
        assert_eq!(newest["hrMean"], 71.3);
        assert_eq!(newest["skinTempHigh"], 36.42);
        assert_eq!(newest["inBedH"], 11.5);
        for h in loaded["history"].as_array_mut().unwrap() {
            h["hrMean"] = Value::Null;
            h["skinTempHigh"] = Value::Null;
            h["inBedH"] = json!(8.0);
        }
        assert_eq!(loaded, plain);
    }

    #[test]
    fn nights_far_apart_are_not_a_run() {
        let mut nights = steady(30);
        let lean = NightBiomarkers {
            skin_temp: Some(35.16),
            lowest_hr: Some(51.7),
            hrv_ms: Some(55.0),
            breath_rate: Some(15.33),
        };
        nights.push(night(30, lean));
        nights.push(night(34, lean));
        let v = symptom_report(&nights);
        assert_eq!(v["status"], "NO_SIGNS", "{v}");
        assert_eq!(v["nightsElevated"], 1);
    }

    /// Whole-number resting HR that never moves has a MAD of zero. The signal must stay
    /// in the check, with a spread that makes a real rise count and one beat not.
    #[test]
    fn a_perfectly_steady_signal_is_still_judged() {
        let flat: Vec<SymptomNight> = (0..14).map(|d| night(d, USUAL)).collect();
        let with = |hr: f64| {
            let mut nights = flat.clone();
            nights.push(night(
                14,
                NightBiomarkers {
                    lowest_hr: Some(hr),
                    ..USUAL
                },
            ));
            symptom_report(&nights)
        };
        let up = with(54.0);
        assert_eq!(
            marker(&up, "LowestHeartRate")["indicatesSymptoms"],
            true,
            "{up}"
        );
        let one_beat = with(51.0);
        assert_eq!(one_beat["status"], "NO_SIGNS", "{one_beat}");
        assert_eq!(one_beat["biomarkers"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn old_nights_leave_the_baseline() {
        // A different normal three months ago must not widen today's band.
        let mut nights: Vec<SymptomNight> = (0..30)
            .map(|d| {
                night(
                    d,
                    NightBiomarkers {
                        lowest_hr: Some(60.0 + (d % 5) as f64),
                        ..USUAL
                    },
                )
            })
            .collect();
        nights.extend(steady(20).into_iter().map(|n| night(n.day + 100, n.marks)));
        nights.push(night(120, USUAL));
        let v = symptom_report(&nights);
        assert_eq!(v["daysWithData"], 18, "{v}");
        assert_eq!(marker(&v, "LowestHeartRate")["upper"], 53.0, "{v}");
    }

    #[test]
    fn a_night_without_readings_waits() {
        let v = then(14, NightBiomarkers::default());
        assert_eq!(v["available"], false);
        assert_eq!(v["status"], "MISSING_LAST_NIGHT_SLEEP");
    }
}
