"""Gradio interface: select an image, predict with 10 models, show a tile map."""
import gradio as gr
import numpy as np
from PIL import Image

# Reuse the prediction logic (no duplicated preprocessing)
from predict import TILE, positions, predict


def build_tile_map(image_path, results):
    """Overlay the average prediction of all models: green = agri, red = non agri."""
    img = Image.open(image_path).convert("RGB")
    # Same enlargement rule as in predict.py for very small images
    img = img.resize((max(img.width, TILE), max(img.height, TILE)))
    pixels = np.asarray(img, dtype="float32")

    # Average probability of each tile over the 10 models
    tile_probs = np.mean([r["probs"] for r in results], axis=0)

    # Accumulate values per pixel, because border tiles overlap
    total = np.zeros(pixels.shape[:2])
    count = np.zeros(pixels.shape[:2])
    coords = [(x, y) for y in positions(img.height) for x in positions(img.width)]
    for (x, y), p in zip(coords, tile_probs):
        total[y:y + TILE, x:x + TILE] += p
        count[y:y + TILE, x:x + TILE] += 1
    heat = (total / count)[..., None]  # shape (H, W, 1)

    # Blend the red-to-green color with the original image
    color = (1 - heat) * np.array([255, 0, 0]) + heat * np.array([0, 255, 0])
    return Image.fromarray((0.6 * pixels + 0.4 * color).astype("uint8"))


def run(image_path):
    """Called when the button is clicked: return summary, table and tile map."""
    if image_path is None:
        raise gr.Error("Please select an image first.")
    results = predict(image_path)

    # Majority vote across the 10 models
    votes = sum(r["class"] == "agricultural" for r in results)
    if votes == 5:
        verdict = "Tie"
    else:
        verdict = "Agricultural" if votes > 5 else "Non agricultural"
    summary = f"### {verdict} ({votes}/10 models say agricultural)"

    # One table row per model
    table = [[r["framework"], r["model"], r["class"],
              f"{r['mean_probability']:.2%}", f"{r['agri_tiles']:.2%}"]
             for r in results]
    return summary, table, build_tile_map(image_path, results)


# Interface layout
with gr.Blocks(title="AgriSat") as demo:
    gr.Markdown("# AgriSat: agricultural land detection")
    with gr.Row():
        image_input = gr.Image(type="filepath", label="Satellite image")
        map_output = gr.Image(label="Tile map (green = agricultural, red = not)")
    button = gr.Button("Predict", variant="primary")
    summary_output = gr.Markdown()
    table_output = gr.Dataframe(
        headers=["Framework", "Model", "Class", "Mean P(agri)", "Agri tiles"])

    # Connect the button to the prediction function
    button.click(run, inputs=image_input,
                 outputs=[summary_output, table_output, map_output])

if __name__ == "__main__":
    demo.launch()  # local server on http://127.0.0.1:7860