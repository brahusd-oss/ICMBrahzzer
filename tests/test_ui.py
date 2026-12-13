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
    d.v_sat.set(True)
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
    root.destroy()
