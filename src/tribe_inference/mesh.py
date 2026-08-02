"""fsaverage5 invariants.

These constants are the contract between the checkpoint's output, the stored
artifact, and the browser renderer. They are defined once so no layer can
hardcode a different count and quietly disagree.
"""

from __future__ import annotations

from dataclasses import dataclass

MESH_ID = "fsaverage5"
VERTICES_PER_HEMISPHERE = 10242
TOTAL_VERTICES = VERTICES_PER_HEMISPHERE * 2  # 20484

#: Activation index 0..10241 is left, 10242..20483 is right.
INDEX_ORDER = "left_then_right"
HEMISPHERES = ("left", "right")

#: The published predictions describe the response five seconds after the
#: stimulus, which is where the haemodynamic response peaks.
HRF_OFFSET_SECONDS = 5.0
TIMEBASE_HZ = 1.0


@dataclass(frozen=True)
class HemisphereSpan:
    name: str
    index_offset: int
    vertex_count: int

    @property
    def index_end(self) -> int:
        """Exclusive upper bound."""
        return self.index_offset + self.vertex_count


def hemisphere_spans() -> tuple[HemisphereSpan, ...]:
    return tuple(
        HemisphereSpan(name=name, index_offset=index * VERTICES_PER_HEMISPHERE,
                       vertex_count=VERTICES_PER_HEMISPHERE)
        for index, name in enumerate(HEMISPHERES)
    )


def locate_vertex(activation_index: int) -> tuple[str, int]:
    """Maps a flat activation index to (hemisphere, vertex within hemisphere)."""
    if not isinstance(activation_index, int) or isinstance(activation_index, bool):
        raise TypeError("activation_index must be an int")
    if not 0 <= activation_index < TOTAL_VERTICES:
        raise IndexError(
            f"activation index {activation_index} is outside 0..{TOTAL_VERTICES - 1}"
        )
    for span in hemisphere_spans():
        if span.index_offset <= activation_index < span.index_end:
            return span.name, activation_index - span.index_offset
    raise AssertionError("hemisphere spans do not cover the index range")
