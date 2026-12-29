"""Bounded, session-local tool facts. Never retain images, masks or Python objects from a cell."""

from ..words import same_name


def _remember(records, key, value, limit):
    records.pop(key, None)
    records[key] = value
    if len(records) > limit:
        del records[next(iter(records))]


class ToolRecords:
    def __init__(self):
        self.turn = 0
        self.motion_seq = 0
        self.measurements = {}
        self.failures = {}
        self.unresolved = {}

    def lookup(self, label, resolved):
        if not isinstance(label, str) or not label:
            return
        key = same_name(label)
        if resolved:
            self.unresolved.pop(key, None)
        else:
            _remember(self.unresolved, key, self.turn, 8)

    def measure(self, thing, scene_seq):
        # Named measurements supersede the last result for that label.
        # Unnamed pixel selections have no shared identity across measurements.
        key = thing.id if thing.label == "object" else thing.label.strip().casefold()
        # A retained mask can be measured again after an action. Use its
        # capture sequence, not the time the depth was queried.
        seq = min((mask.seq for mask in thing.masks.values()), default=scene_seq)
        previous = self.measurements.get(key)
        if previous and seq <= previous[0]:
            return
        self.lookup(thing.label, thing.found)
        if not thing.found:
            if previous:
                self.measurements[key] = (seq, previous[1], False)
            return
        _remember(self.measurements, key, (seq, f"T{self.turn} {str(thing)[:400]}", True), 8)

    def failure(self, action, reason):
        action = action[:180]
        _remember(self.failures, action, f"T{self.turn} {action} · {str(reason)[:300]}", 4)

    def move_failed(self, move, reason):
        pitch, yaw, roll = move.target_angles
        xyz = ", ".join(f"{v:.4f}" for v in move.target)
        mode = "试算" if move.dry_run else "实机请求"
        self.failure(
            f"{move.arm} {mode} {move.path} 目标 ({xyz}) m "
            f"pitch={pitch:g}° yaw={yaw:g}° roll={roll:g}°",
            reason,
        )

    def block(self):
        lines = []
        if self.measurements:
            lines.append("最近测量（米）")
            for seq, text, found in self.measurements.values():
                stale = not found or seq <= self.motion_seq
                lines.append(("待复核 · " if stale else "") + text)
        if self.failures:
            lines.append("近期运动失败记录")
            lines.extend(self.failures.values())
        return "\n".join(lines)
