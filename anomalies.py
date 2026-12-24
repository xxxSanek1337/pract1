import sys
import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp("2026-07-01T00:00:00+03:00")  # срез наблюдения
MAX_BH = 48.0          # порог длительности этапа, рабочих часов
RETURN_LIMIT = 2       # с этого числа возвратов руководителем - многократный возврат

EXPECTED_ROLE = {
    "Проверка заявки": "specialist",
    "Согласование руководителем": "manager",
    "Согласование бюджета": "finance",
    "Проверка договора": "legal",
    "Исполнение заявки": "procurement",
    "Доработка заявки": "requester",
    "Внеплановая проверка": "auditor",
}


def business_hours(start, end):
    """Рабочие часы между start и end: пн-пт, 09:00-18:00, без обеда и праздников."""
    if pd.isna(end) or end <= start:
        return 0.0
    total = 0.0
    day = start.normalize()
    while day <= end:
        if day.weekday() < 5:
            lo = max(day + pd.Timedelta(hours=9), start)
            hi = min(day + pd.Timedelta(hours=18), end)
            if hi > lo:
                total += (hi - lo).total_seconds() / 3600
        day += pd.Timedelta(days=1)
    return total


def main(src, out_path):
    df = pd.read_csv(src, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df["EventIndex"] = df["EventIndex"].astype(int)
    df["ts"] = pd.to_datetime(df["Timestamp"], format="ISO8601")
    df["Amount"] = df["Amount"].astype(float)
    df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

    # --- задания: создание + закрытие по TaskId ---
    created = df[df.EventType == "task_created"][
        ["ProcessInstanceId", "TaskId", "ActivityName", "ts", "EventIndex"]
    ].rename(columns={"ts": "t_c", "EventIndex": "i_c"})
    done = df[df.EventType == "task_completed"][
        ["TaskId", "UserId", "Role", "Result", "ts", "EventIndex"]
    ].rename(columns={"ts": "t_d", "EventIndex": "i_d"})
    tasks = created.merge(done, on="TaskId", how="left", validate="one_to_one")
    tasks["is_done"] = tasks.t_d.notna()

    m = tasks.is_done
    tasks["done_bh"] = np.nan
    tasks["open_bh"] = np.nan
    tasks.loc[m, "done_bh"] = [business_hours(a, b) for a, b in zip(tasks.loc[m, "t_c"], tasks.loc[m, "t_d"])]
    tasks.loc[~m, "open_bh"] = [business_hours(a, CUTOFF) for a in tasks.loc[~m, "t_c"]]

    medians = tasks[m].groupby("ActivityName").done_bh.median().to_dict()

    proc = df[df.EventType == "process_started"].set_index("ProcessInstanceId")
    endr = df[df.EventType == "process_completed"].set_index("ProcessInstanceId")

    by_task = {k: g for k, g in tasks.groupby("ProcessInstanceId")}
    by_ev = {k: g for k, g in df.groupby("ProcessInstanceId")}

    # диагностика сумм: считаем, но в anomalies.csv не пишем
    amt_outliers = 0
    for rt, g in proc.groupby("RequestType"):
        q1, q3 = g.Amount.quantile([0.25, 0.75])
        fence = q3 + 3 * (q3 - q1)
        amt_outliers += int((g.Amount > fence).sum())

    rows = []

    def add(pid, typ, txt):
        rows.append({"ProcessInstanceId": pid, "AnomalyType": typ, "Explanation": txt})

    for pid, p in proc.iterrows():
        rtype, req = p.RequestType, p.UserId
        T = by_task.get(pid, tasks.iloc[0:0]).sort_values("i_c")
        ev = by_ev[pid]
        end_res = endr.loc[pid, "Result"] if pid in endr.index else None

        # 1. порядок событий и срез
        if (ev.ts.diff().dt.total_seconds() < 0).any():
            add(pid, "Нарушен порядок событий", "Время события меньше предыдущего при сортировке по EventIndex")
        late = ev[ev.ts >= CUTOFF]
        if len(late):
            add(pid, "Событие после среза",
                f"{len(late)} событ. после 2026-07-01 00:00; первое: {late.EventType.iloc[0]} в {late.Timestamp.iloc[0]}")

        def sel(act, res=None):
            x = T[(T.ActivityName == act) & T.is_done]
            return x[x.Result == res] if res else x

        def allx(act):
            return T[T.ActivityName == act]

        mgr_ok = sel("Согласование руководителем", "accept")
        bud = sel("Согласование бюджета")
        ex = sel("Исполнение заявки")
        legal = sel("Проверка договора")
        chk = allx("Проверка заявки")
        ret = sel("Согласование руководителем", "return")
        rej = sel("Согласование руководителем", "reject")
        dork = sel("Доработка заявки")
        aud = allx("Внеплановая проверка")

        b_i = bud.i_d.min() if len(bud) else np.inf
        m_i = mgr_ok.i_d.min() if len(mgr_ok) else np.inf
        ex_all = allx("Исполнение заявки")
        ex_c = ex_all.i_c.min() if len(ex_all) else np.inf
        leg_i = legal.i_d.min() if len(legal) else np.inf

        # 2. порядок согласований
        skip_mgr = np.isfinite(b_i) and not m_i < b_i
        if skip_mgr:
            txt = (f"бюджет согласован (событие {int(b_i)}), но согласования руководителем до него нет")
            if end_res == "fulfilled":
                txt += "; процесс завершён как fulfilled, этап «Согласование руководителем» не выполнялся"
            add(pid, "Пропуск согласования руководителем", txt)
        if len(ex) and not len(bud):
            add(pid, "Исполнение без согласования бюджета", "задание исполнения закрыто, согласования бюджета нет")
        if np.isfinite(b_i) and ex_c < b_i:
            add(pid, "Исполнение создано до бюджета",
                f"исполнение создано (событие {int(ex_c)}) раньше закрытия бюджета (событие {int(b_i)})")
        if rtype == "contract" and len(ex) and not leg_i < ex_c:
            add(pid, "Исполнение без юридической проверки",
                "договорная заявка: исполнение создано без проверки договора юристом")
        if rtype != "contract" and len(legal):
            add(pid, "Юридическая проверка не по договору", f"{rtype}-заявка проходила юридическую проверку")

        # 3. возвраты и повторные проверки
        if len(chk) > 1 and len(dork) < len(chk) - 1:
            add(pid, "Повторная проверка без возврата",
                f"проверка заявки выполнена {len(chk)} раз, доработок {len(dork)}")
        if len(dork) > len(ret):
            add(pid, "Доработка без возврата", f"доработок {len(dork)}, возвратов руководителем {len(ret)}")
        if len(ret) >= RETURN_LIMIT:
            add(pid, "Многократный возврат",
                f"руководитель вернул заявку {len(ret)} раз(а); типично 0-1; требуется ручная проверка причин")

        # 4. отказ и результат завершения
        if len(rej):
            r_i = rej.i_d.min()
            if (T.i_c > r_i).any():
                add(pid, "Действия после отказа", "после отказа руководителя создано ещё задание")
        if end_res == "rejected" and not len(rej):
            add(pid, "Несоответствие результата завершения", "процесс завершён как отказ без отказа руководителя")
        if end_res == "fulfilled" and len(rej):
            add(pid, "Несоответствие результата завершения", "отказ руководителя, но процесс завершён как исполненный")
        if end_res == "fulfilled":
            miss = []
            if not len(mgr_ok): miss.append("руководитель")
            if not len(bud): miss.append("бюджет")
            if not len(ex): miss.append("исполнение")
            if rtype == "contract" and not len(legal): miss.append("юрист")
            # пропуск руководителя при согласованном бюджете уже отмечен выше
            if miss == ["руководитель"] and skip_mgr:
                pass
            elif miss:
                add(pid, "Завершено без обязательных этапов", "не выполнено: " + ", ".join(miss))

        # 5. внеплановые проверки
        if len(aud):
            add(pid, "Внеплановая проверка аудитором",
                f"{len(aud)} задание(я) auditor; сам факт редкости не доказывает нарушения, требуется ручная проверка")

        # 6. самоодобрение
        spec_users = set(sel("Проверка заявки").UserId) - {""}
        mgr_users = set(mgr_ok.UserId) - {""}
        exec_users = set(sel("Исполнение заявки").UserId) - {""}
        if req and req in (spec_users | mgr_users | exec_users):
            add(pid, "Самоодобрение",
                f"инициатор заявки {req} сам закрыл этап проверки/согласования своей заявки (result accept)")
        if spec_users & mgr_users:
            add(pid, "Самоодобрение", "один пользователь выполнил проверку и согласование руководителем")

        # 7. роли и длительности закрытых заданий
        for _, r in T[T.is_done].iterrows():
            exp = EXPECTED_ROLE.get(r.ActivityName)
            if exp and r.Role != exp:
                add(pid, "Неожиданная роль исполнителя",
                    f'этап "{r.ActivityName}" закрыт ролью {r.Role} (пользователь {r.UserId}), ожидалась {exp}')
            if r.done_bh > MAX_BH:
                add(pid, "Длительность этапа сверх 48 раб. ч",
                    f'этап "{r.ActivityName}": {r.done_bh:.0f} раб. ч при медиане '
                    f'{medians.get(r.ActivityName, 0):.1f} ч и пороге 48 раб. ч')

        # 8. открытые задания дольше порога
        for _, r in T[~T.is_done].iterrows():
            if r.open_bh > MAX_BH:
                add(pid, "Задание открыто дольше 48 раб. ч",
                    f'этап "{r.ActivityName}": открыто не менее {r.open_bh:.0f} раб. ч на дату среза '
                    f'(порог 48 раб. ч); требуется ручная проверка, открытая заявка сама по себе не аномалия')

    out = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    out.to_csv(out_path, index=False, encoding="utf-8")

    print(f"Процессов: {len(proc)}, событий: {len(df)}, заданий: {len(tasks)}")
    print(f"Строк в {out_path}: {len(out)}, процессов с аномалиями: {out.ProcessInstanceId.nunique()}")
    print(out.AnomalyType.value_counts().to_string())
    print(f"Суммовых выбросов (Q3+3IQR) проверено и не включено: {amt_outliers}")
    print("Типичные длительности (медиана раб. ч):",
          {k: round(v, 1) for k, v in medians.items()})


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "students.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "anomalies.csv"
    main(src, dst)
