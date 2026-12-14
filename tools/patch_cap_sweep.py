import pathlib

p = pathlib.Path("bmkgen/cap_tasks.py")
s = p.read_text()

# ---------------------------------------------------------------- template
tpl_anchor = '''    "push_pose": {"caps": ["NPH", "SPA", "PHY"], "sampler": "push_pose", "card": "push_pose", "t_max": 420,'''
tpl = '''    "tool_sweep": {"caps": ["TOOL", "NPH", "SPA"], "sampler": "sweep", "card": "sweep", "t_max": 600,
                   "null": ["not_swept"],
                   "skills": ["navigate(src)", "grasp(tool)", "lift(tool)", "for o in objs: push(o, pan)",
                              "place(tool, src)", "release(tool)"],
                   "desc": "sweep the bits lying on the table into the dustpan with a brush / broom held in the "
                           "hand (the hand never touches the bits; the dustpan stays where it is)"},
'''
assert tpl_anchor in s
s = s.replace(tpl_anchor, tpl + tpl_anchor)

# ---------------------------------------------------------------- sampler
sam_anchor = "def _s_push_contact(S, tp):"
sampler = '''def _s_sweep(S, tp):
    """TSW-1: broom, dustpan and the bits at fixed poses; every bit is pushed to the same point in the pan's mouth
    with the held tool (primitives: tool push). The pan is pinned: sweeping into it must not shove it along."""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    tid, pid = b["tool"], b["pan"]
    objs = list(b["objs"])
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("tool_sweep needs bind.fixed {stance, at}")
    ids = set([tid, pid] + objs)
    removed = sum((w.scene_prims_of(x) for x in ids), [])
    st = fixed_stance(S, src, fx)
    pprim, tprim = S.uprim(pid), S.uprim(tid)
    prims = {pid: pprim, tid: tprim}
    plc = fixed_placements(S, src, st, fx, prims=prims)
    _fixed_check(S, src, plc, removed, gap=float(b.get("gap_m") or 0.015))
    by_id = {}
    for p_ in plc:
        by_id.setdefault(p_.asset_id, []).append(p_)
    tpl_, ppl = by_id[tid][0], by_id[pid][0]
    pa = w.asset(pid)
    # the goal of every push: a point inside the pan's mouth (stance frame offset from the pan's origin)
    off = b.get("pan_goal") or [0.0, 0.0]
    c, s_ = math.cos(st[2]), math.sin(st[2])
    g = (ppl.xyz[0] + c * float(off[0]) - s_ * float(off[1]), ppl.xyz[1] + s_ * float(off[0]) + c * float(off[1]))
    tg = [_grasp_tg(S, tpl_)]
    for p_ in plc:
        if p_.asset_id in objs:
            tg.append({"kind": "touch", "obj": None, "xyz": [float(p_.xyz[0]), float(p_.xyz[1]), float(p_.xyz[2])],
                       "approach": "top"})
    tg.append({"kind": "touch", "obj": None, "xyz": [float(g[0]), float(g[1]), float(src.top_z)], "approach": "top"})
    geo = _common_geo(S, src, st, pprim, pa)
    geo["goal_xy"] = [round(g[0], 4), round(g[1], 4)]
    geo["n_required"] = int(b.get("n_required") or max(1, len(objs) - 1))
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=tpl_.xyz[:2])
    L.params["targets"] = {"pan": [round(g[0], 4), round(g[1], 4), round(src.top_z, 4)],
                           "src": [float(tpl_.xyz[0]), float(tpl_.xyz[1]), round(src.top_z, 4)]}
    roles = {"tool": tprim, "pan": pprim}
    k = 0
    for aid in objs:                                   # d1..dn in the order of bind.objs
        for p_ in by_id.get(aid, []):
            k += 1
            roles[f"d{k}"] = p_.prim
    L.params["card_objs"] = roles
    L.params["pinned"] = [pprim]
    L.params["min_object_gap_m"] = float(b.get("gap_m") or 0.015)
    return L


'''
assert sam_anchor in s
s = s.replace(sam_anchor, sampler + sam_anchor)

# ---------------------------------------------------------------- card
card_anchor = '''    if kind == "push_onto":      # PSH-1 (12-11): slid onto the pad, never lifted'''
card = '''    if kind == "sweep":          # TSW-1 (12-11): bits swept into the dustpan with a held tool
        nd = n_roles["d"]
        params = {"tool": _ref(cat(b["tool"])), "pan": _ref(cat(b["pan"])), "geo": {"type": "text"}}
        movers = []
        for i in range(1, nd + 1):
            params[f"d{i}"] = _ref(cat(b["objs"][min(i - 1, len(b["objs"]) - 1)]))
            movers.append(f"$d{i}")
        need = int(b.get("n_required") or max(1, nd - 1))
        in_pan = {"local_box_count_ge": {"objs": movers, "frame": "$pan", "lo": "$geo.box_lo", "hi": "$geo.box_hi",
                                         "n": need}}
        hand_item = {"ever": {"any": [{"lifted": {"obj": o, "min_cm": 4}} for o in movers]}}
        steps = [{"id": "tool_grasped", "expr": {"holding": {"obj": "$tool"}}},
                 {"id": "swept", "expr": in_pan, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "swept"}}, {"not": hand_item}]}
        fails = {"no_tool": {"desc": "没拿扫帚 / 刷子", "when": {"not": {"step_done": {"id": "tool_grasped"}}}},
                 "not_swept": {"desc": f"回合结束时簸箕里不足 {need} 个", "when": {"not": in_pan}},
                 "hand_on_item": {"desc": "直接用手拿了碎屑（要求用工具扫）", "when": hand_item},
                 "pan_moved": {"desc": "簸箕被推动 ≥ 3 cm", "when": {"ever": {"moved_from_start": {"obj": "$pan", "min_cm": 3.0}}}},
                 "item_on_floor": {"desc": "碎屑被扫到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$tool", "$pan"] + movers, instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(["$tool", "$pan"] + movers, cm=5.0)})
        return c
'''
assert card_anchor in s
s = s.replace(card_anchor, card + card_anchor)
p.write_text(s)
print("ok")
