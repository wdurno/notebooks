"""Reader notes for the interactive editions, separate from film captions."""

LANDSCAPE_KEYS = (
    "landscape-observed-projection", "landscape-smoothed-projection",
    "landscape-observed-metric", "landscape-smoothed-metric",
)
TERRAIN_KEYS = tuple(
    f"terrain-{period}-{degree}-{strategy}"
    for period in ("acquisition", "complete")
    for degree in ("affine", "quadratic")
    for strategy in ("projection", "metric")
)

EXACT = (
    "This is an exact Fisher surface for a two-parameter adapter on a frozen network, "
    "not a slice of the unmodified network's weights. The adapter biases steering in "
    "three phases of each approach: the first two use separate knobs, and the third "
    "uses their scaled product. The phases contain disjoint probe states, so their "
    "Fisher contributions can be rescaled separately to draw the saddle in 3D "
    "without distorting local predictive lengths or angles."
)

ENDPOINT = (
    "Near the final network, we chose two local weight directions using the Fisher "
    "geometry and the movement late in training. Varying the weights along those "
    "directions gives the small reference sheet, a two-dimensional slice of the full "
    "policy family. The actual path was free to move in every weight direction."
)

GAME = (
    "Crosswind is a fixed game: a glider thrusts left, coasts, or thrusts right "
    "as six rings descend and lateral gusts push it off course. It can see the "
    "next two openings and the wind. A clean crossing earns +1; a miss costs 1. "
    "Neither the rules nor difficulty change during learning."
)


def descriptions(key, packet, settings):
    requires_notes = key in LANDSCAPE_KEYS or key in TERRAIN_KEYS
    if requires_notes or "descriptionSections" in packet:
        sections = packet.get("descriptionSections")
        if not isinstance(sections, list) or (requires_notes and not sections) or not all(
            isinstance(section, dict) and all(
                isinstance(section.get(field), str) and section[field].strip()
                for field in ("heading", "text")
            )
            for section in sections
        ):
            raise ValueError(f"Expected reader notes in descriptionSections for {key!r}")
        return sections

    probes = settings["probe_count"]
    fisher = (
        f"The {probes:,} probe states came from gameplay and stay fixed. At each state "
        "we sum over all three possible actions with their policy probabilities. "
        "That gives the exact conditional Fisher for this state bank, not an outer-product "
        "estimate from the actions that happened to be taken."
    )
    if key in {"sde-small", "sde", "sde-large"}:
        batch = packet["meta"]["sample_size"]
        path = (
            "The white spiral is a prescribed flow, not a teacher. Gold and cyan are "
            "simulations of that flow with Fisher-scaled noise, not trained policies. "
            f"Here m = {batch:,} sets the noise scale for a hypothetical fresh batch: "
            "larger batches reduce the local noise, not the underlying drift."
        )
        geometry = EXACT
    elif key == "tracking":
        batch = settings["teacher_batch"]
        path = (
            "White is an external teacher whose steering biases follow a prescribed "
            f"spiral. Gold and cyan are learners fitted to independent batches of {batch:,} "
            "state-action examples from that same teacher, with a Fisher-weighted "
            "penalty that keeps each fit near its previous estimate. Lavender fits the "
            "expected loss instead of sampling; it is not the average of the noisy paths."
        )
        geometry = EXACT
    elif key == "adapter":
        path = (
            "Gold starts from a deliberately displaced adapter. It completes flights "
            "and updates only its two steering knobs from game rewards between batches "
            "of episodes. The original network stays frozen. No teacher or prescribed "
            "spiral steers these updates."
        )
        geometry = EXACT
    elif key in {"whole", "whole-global"}:
        path = (
            "Gold and cyan are independent training runs from fresh initializations. "
            "All policy layers learn from game rewards, with weights held fixed during "
            "each batch of flights. We recorded the action predictions after every "
            "accepted update; there is no teacher."
        )
        if key == "whole":
            projection = (
                "The fixed 3D view preserves the two selected tangent directions at "
                "the endpoint, but it loses other changes in predictions and need not "
                "preserve distances elsewhere."
            )
        else:
            projection = (
                "This view uses PCA to pick three axes that show the largest variation "
                "in the recorded square-root predictions across the whole gold run. "
                "It shows the same Fisher-derived endpoint sheet from a different "
                "projection, not a new manifold. PCA does not preserve all predictive "
                "distances, and its axes are not the two endpoint Fisher directions."
            )
        geometry = ENDPOINT + " " + projection
    else:
        raise ValueError(f"No interactive description for {key!r}")

    game = GAME
    if packet.get("inset"):
        game += (
            " The inset replays one flight by the frozen policy at the labeled "
            "checkpoint. It is not a replay of the training updates above it."
        )
    return [
        {"heading": "How the paths are made", "text": path},
        {"heading": "Where the geometry comes from", "text": geometry + " " + fisher},
        {"heading": "The game", "text": game},
    ]
