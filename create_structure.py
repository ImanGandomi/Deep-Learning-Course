import os

chapters = [
    "chapter_01_mlp_regression",
    "chapter_02_mlp_classification",
    "chapter_03_cnn",
    "chapter_04_rnn",
    "chapter_05_transformer",
    "chapter_06_gan",
    "chapter_07_knowledge_distillation",
    "chapter_08_computer_vision",
    "chapter_09_nlp",
    "chapter_10_audio_processing",
    "chapter_11_gnn",
]

for c in chapters:
    os.makedirs(c, exist_ok=True)

    readme_path = os.path.join(c, "README.md")
    main_path = os.path.join(c, "main.py")

    if not os.path.exists(readme_path):
        with open(readme_path, "w") as f:
            f.write(f"# {c.replace('_', ' ').title()}\n")

    if not os.path.exists(main_path):
        with open(main_path, "w") as f:
            f.write("# main implementation will be added here\n")

print("Folders and files created successfully!")
