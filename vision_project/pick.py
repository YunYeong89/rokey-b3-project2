"""Run the complete M0609/RG2 scan, re-observation, grasp, 10 mm lift and extraction flow."""


def main():
    from vision_project.detection import main as run
    run(pick=True)


if __name__ == '__main__':
    main()
