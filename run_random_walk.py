"""Run the paper's deterministic walk functions on the bundled 120-vessel data."""
from pathlib import Path

import hige.shared.random_walk as walks


def main():
    root = Path(__file__).resolve().parent
    for name, digest in walks.P.read(root / "files.json").items():
        assert walks.P.sha(root / name) == digest, name
    for task in ("next_port", "link_prediction"):
        source = root / "data" / task
        if task == "next_port":
            walks.TC = source
        for label, variant in (("FON", "FON_raw"), ("HiSN", "HiSN_smooth")):
            folder = source / "graphs" / variant
            graph, kernel, projection, audit = walks.graph_load(folder)
            out = root / "results" / "walk" / task / label
            out.mkdir(parents=True, exist_ok=True)
            item = {"source": str(source)}
            if task == "next_port":
                representation = walks.P.unpack(folder / "representation.pkl")
                walks.verify_projection(representation, kernel, projection, graph)
                rows = walks.evaluate_trajectory(item, graph, kernel, projection, representation, out)
            else:
                rows = walks.evaluate_link(item, graph, kernel, projection, out)
            walks.P.save(out / "metrics.json", {"graph": audit, "metrics": rows})
            print(out / "metrics.json")


if __name__ == "__main__":
    main()
