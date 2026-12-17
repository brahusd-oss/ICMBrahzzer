import time

import pytest

tk = pytest.importorskip("tkinter")


def test_app_builds_and_calculates():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.ui.tk_app import App

    app = App(root)
    app.calculate()
    for _ in range(200):
        root.update()
        if app.analysis is not None:
            break
        time.sleep(0.05)
    assert app.analysis is not None
    assert app.analysis.ev.sum() == pytest.approx(app.t.remaining_pool)
    # player rows are in action order: UTG first ... BB last
    assert [r["pos"] for r in app.seat_rows] == ["UTG", "UTG1", "UTG2", "LJ", "HJ", "CO", "BU", "SB", "BB"]
    app.v_nplayers.set("3")
    app._players_count_changed()
    assert [r["pos"] for r in app.seat_rows] == ["BU", "SB", "BB"]
    for r, (name, stack) in zip(app.seat_rows, [("Hero", "1.2m"), ("", "850k"), ("Villain", "25bb")]):
        r["name"].set(name)
        r["stack"].set(stack)
    app.on_setup_changed()
    assert [p.stack for p in app.t.table] == [1_200_000, 850_000, 25 * app.t.bb]
    assert app.t.positions() == ["BU", "SB", "BB"] and app.t.table[0].name == "Hero"
    # regular antes: 1/8 of a big blind from every player
    app.v["ante"].set("1/8bb")
    app.v_ante_type.set("Every player")
    app.on_setup_changed()
    assert app.t.ante == pytest.approx(app.t.bb / 8) and app.t.ante_type == "each"
    assert app.t.ante_total() == pytest.approx(3 * app.t.bb / 8)
    # pasted list with positions in any order
    from icmbrahzzer.ui.tk_app import parse_seat_lines
    rows = parse_seat_lines("BB: 8\nBTN 8\nSB Hero 78", app.t.bb)
    assert rows == [("Player 1", "8"), ("Hero", "78"), ("Player 3", "8")]
    root.destroy()


def test_solver_tab_solves_and_locks():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.core.tournament import Player, Tournament
    from icmbrahzzer.solver.solve import SolveSettings
    from icmbrahzzer.ui.tk_app import App

    app = App(root)
    app.t = Tournament(entrants=3, players_left=3, payouts=[50, 30, 20], sb=50, bb=100, ante=100, button=0,
                       table=[Player(f"P{i}", 1500) for i in range(3)])
    app.load_model_into_ui()
    tab = app.solver_tab
    tab.v_preset.set("Push / fold + SB limp")
    tab._preset_picked()
    tab.solve_settings = SolveSettings(iterations=60, target_pct=0.0, check_every=30, threads=2)

    def wait():
        for _ in range(1200):
            root.update()
            if not tab.busy:
                return
            time.sleep(0.05)

    tab.solve()
    wait()
    assert tab.res is not None and tab.solver.iterations > 0
    nd = tab.solver.tree.nodes[0]
    tab.v_top_act.set("All-in")
    tab.v_top_pct.set("50")
    tab.lock_top()
    assert 0 in tab.solver.locks
    tab.solve()
    wait()
    from icmbrahzzer.solver import cards
    assert cards.range_pct(tab.res.strategy[0][nd.actions.index("All-in")]) == pytest.approx(50, abs=0.5)
    saved = tab.to_dict()
    assert saved["locks"] and saved["tree"]["limp"] == "sb"
    # reopening the same spot: the saved solve loads instantly instead of solving again
    tab.from_dict(saved)
    tab.solve()
    wait()
    assert "Loaded your saved solve" in tab.l_prog.cget("text")
    assert cards.range_pct(tab.res.strategy[0][nd.actions.index("All-in")]) == pytest.approx(50, abs=0.5)
    root.destroy()


def test_training_dialog_runs_a_spot(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.ui.tk_app import App
    from icmbrahzzer.training import dataset

    app = App(root)
    app.training_dialog()
    d = app._training
    d.v_dir.set(str(tmp_path))
    d.v_acc.set("Fast")
    d.v_min.set("3")
    d.v_max.set("3")
    d.v_spots.set("1")
    d.start()
    for _ in range(2400):
        root.update()
        if d.gen is None:
            break
        time.sleep(0.05)
    assert dataset.stats(tmp_path)[0] == 1, d.log.get(0, "end")
    assert "1 spots saved" in d.l_status.cget("text")
    d.v_mode.set("satellite")
    d._show_stages()
    d.v_spots.set("1")
    d.start()
    for _ in range(2400):
        root.update()
        if d.gen is None:
            break
        time.sleep(0.05)
    assert dataset.stats(tmp_path)[0] == 2, d.log.get(0, "end")
    assert "Satellite" in d.log.get(0)
    d.v_mode.set("pko")
    d._show_stages()
    d.v_spots.set("1")
    d.start()
    for _ in range(2400):
        root.update()
        if d.gen is None:
            break
        time.sleep(0.05)
    assert dataset.stats(tmp_path)[0] == 3, d.log.get(0, "end")
    assert d.log.get(0).split(" ", 1)[1].startswith("PKO ")
    root.destroy()


def test_stacks_default_to_big_blinds_and_convert(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.ui.tk_app import App

    app = App(root)
    t = app.t
    assert app.v_unit.get() == "Big blinds"
    chips = [p.stack for p in t.table]
    shown = [r["stack"].get() for r in app.seat_rows]
    # the default chip counts are shown converted to big blinds (rows are in action order)
    assert sorted(float(x) for x in shown) == pytest.approx(sorted(round(c / t.bb, 2) for c in chips), abs=0.01)
    side = app.seat_rows[0]["bb"].cget("text")
    assert side.replace(",", "").isdigit()          # the chip count is shown beside the bb box
    # nothing is lost converting the default chips to big blinds and reading them back
    app.on_setup_changed()
    assert sorted(p.stack for p in app.t.table) == sorted(chips)
    # a plain number is big blinds, k/m are chips
    app.seat_rows[0]["stack"].set("12.5")
    app.seat_rows[1]["stack"].set("850k")
    app.on_setup_changed()
    assert app.t.table[0].stack == pytest.approx(12.5 * t.bb)
    assert app.t.table[1].stack == pytest.approx(850_000)
    # changing the big blind keeps stacks in big blinds
    app.v["bb"].set(str(t.bb * 2))
    app.on_setup_changed()
    bb = app.t.bb
    assert app.t.table[0].stack == pytest.approx(12.5 * bb)  # still 12.5bb at the new big blind
    # chip counts typed by mistake in bb mode are flagged
    app.seat_rows[2]["stack"].set("1250000")
    app.on_setup_changed()
    assert "looks like a chip count" in app.l_status.cget("text")
    app.seat_rows[2]["stack"].set("30")
    app.on_setup_changed()
    # switching to chips converts the boxes
    app.v_unit.set("Chips")
    app._unit_changed()
    assert app.seat_rows[0]["stack"].get() == f"{12.5 * bb:.0f}"
    assert app.seat_rows[2]["stack"].get() == f"{30 * bb:.0f}"
    app.v_unit.set("Big blinds")
    app._unit_changed()
    assert app.seat_rows[0]["stack"].get() == "12.5"
    root.destroy()


def test_leak_finder_window_imports_grades_and_reports(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.leaks.app import LeakApp
    from icmbrahzzer.leaks.store import Store
    from tests.test_leaks import CP, write_fixture

    p, q = write_fixture(tmp_path)
    f = tmp_path / "cp.txt"
    f.write_text(CP, encoding="utf-8")
    app = LeakApp(root, Store(tmp_path / "data"))
    r = app.do_import([p, q, f])
    assert r["hands"] == 4
    assert len(app.t_tours.tv.get_children()) == 3
    app.v_threads.set("2")
    app.grade_all()
    for _ in range(4800):
        root.update()
        if app.worker and not app.worker.is_alive() and app.b_grade.instate(["!disabled"]):
            break
        time.sleep(0.05)
    assert "2 decisions graded" in app.l_summary.cget("text")
    rows = app.t_groups.tv.get_children()
    assert app.t_groups.tv.set(rows[0], "Group") == "Facing a shove"
    app.t_groups.tv.selection_set(rows[0])
    app.group_to_mistakes()
    m = app.t_mist.tv.get_children()
    assert len(m) == 1 and app.t_mist.tv.set(m[0], "Hand") == "AA"
    app.t_mist.tv.selection_set(m[0])
    app.show_detail()
    txt = app.tx_detail.get("1.0", "end")
    assert "← you" in txt and "Too tight" in txt
    skipped = [app.t_skip.tv.set(i, "Reason") for i in app.t_skip.tv.get_children()]
    assert any("Needs tournament info" in s for s in skipped)
    root.destroy()



def test_bounties_in_the_main_app(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.ui.tk_app import App, KO_CHOICES

    app = App(root)
    n = len(app.seat_rows)
    app.v_ko.set(KO_CHOICES["pko"])
    app._ko_changed()
    assert len(app.seat_rows) == n
    heads = [w.cget("text") for w in app.f_seats.grid_slaves(row=0)]
    assert "Bounty $" in heads
    for k, r in enumerate(app.seat_rows):
        r["bounty"].set(str(k + 1))
    app.v_fbounty.set("2.5")
    app.on_setup_changed()
    assert app.t.ko == "pko" and app.t.field_bounty == 2.5
    assert sorted(p.bounty for p in app.t.table) == [float(k + 1) for k in range(n)]
    # survives a save / load
    from icmbrahzzer.core.tournament import Tournament
    t2 = Tournament.from_json(app.t.to_json())
    assert t2.ko == "pko" and sorted(p.bounty for p in t2.table) == [float(k + 1) for k in range(n)]
    app.v_ko.set(KO_CHOICES["none"])
    app._ko_changed()
    assert app.t.ko == "none" and "Bounty $" not in [w.cget("text") for w in app.f_seats.grid_slaves(row=0)]
    root.destroy()
