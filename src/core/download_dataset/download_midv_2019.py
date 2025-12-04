from core.config import DATA_DIR
import midv500

dataset_dir = str(DATA_DIR / "midv2019_data")
export_dir = str(DATA_DIR / "midv2019_data")

dataset_name = "midv2019"
midv500.download_dataset(dataset_dir, dataset_name)

# set the desired name of the coco file, coco file will be exported as "filename + '_coco.json'"
filename = "midv2019"

# convert midv500 annotations to coco format
midv500.convert_to_coco(dataset_dir, export_dir, filename)
