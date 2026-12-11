"""Instance-number manager (paper Fig. 4).

For each task popped from the FIFO queue:
  API exists?            no  -> drop
  in scaling cool-down?  yes -> push back into the queue
  retrieve expected instances (clamped to [min, max])
  due within `interval` seconds?  no -> push back;  yes -> change the deployment

A newer plan for an API replaces any queued tasks of that API.
Backends: DryRunBackend (simulation / tests) and KubernetesBackend.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class ScaleTask:
    api: str
    due: float      # seconds: when the capacity should be in place
    pods: int


@dataclass
class ApiState:
    replicas: int
    min_pods: int = 1
    max_pods: int = 100
    last_scale: float = float("-inf")
    history: list = field(default_factory=list)  # (time, old, new)


class DryRunBackend:
    def __init__(self):
        self.calls = []

    def scale(self, api: str, pods: int, now: float) -> None:
        self.calls.append((now, api, pods))


class KubernetesBackend:
    """Patches deployments/<api> in a namespace via the scale subresource."""

    def __init__(self, namespace: str = "default", in_cluster: bool = True):
        from kubernetes import client, config
        config.load_incluster_config() if in_cluster else config.load_kube_config()
        self.api, self.ns = client.AppsV1Api(), namespace

    def scale(self, api: str, pods: int, now: float) -> None:
        self.api.patch_namespaced_deployment_scale(api, self.ns, {"spec": {"replicas": int(pods)}})


class ResourceManager:
    def __init__(self, backend, cooldown_s: float = 180.0, interval_s: float = 60.0,
                 lead_s: float = 0.0, stale_s: float = 600.0):
        self.backend = backend
        self.cooldown_s, self.interval_s, self.lead_s, self.stale_s = cooldown_s, interval_s, lead_s, stale_s
        self.queue: deque[ScaleTask] = deque()
        self.apis: dict[str, ApiState] = {}

    def register(self, api: str, replicas: int, min_pods: int = 1, max_pods: int = 100) -> None:
        self.apis[api] = ApiState(replicas, min_pods, max_pods)

    def submit_plan(self, api: str, plan: list[tuple[float, int]]) -> None:
        self.queue = deque(t for t in self.queue if t.api != api)
        for due, pods in plan:
            self.queue.append(ScaleTask(api, float(due), int(pods)))

    def step(self, now: float) -> None:
        keep: deque[ScaleTask] = deque()
        due: dict[str, ScaleTask] = {}
        for task in self.queue:
            if task.api not in self.apis:                     # API exists? no -> done
                continue
            if now - task.due > self.stale_s:                 # plan expired
                continue
            if task.due - self.lead_s - now >= self.interval_s:   # temporal interval check
                keep.append(task)                             # not yet due -> requeue
            elif task.api not in due or task.due > due[task.api].due:
                due[task.api] = task                          # latest due task supersedes older ones
        for api, task in due.items():
            st = self.apis[api]
            if now - st.last_scale < self.cooldown_s:         # cooling phase -> requeue
                keep.appendleft(task)
                continue
            target = min(max(task.pods, st.min_pods), st.max_pods)
            if target != st.replicas:
                st.history.append((now, st.replicas, target))
                st.replicas, st.last_scale = target, now
                self.backend.scale(api, target, now)
        self.queue = keep
