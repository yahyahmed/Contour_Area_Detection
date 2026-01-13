from PIL import Image

img = Image.open("floor_plan_4.png")
print(img.info)

def get_image_dpi(image_path):
    img = Image.open(image_path)
    dpi = img.info.get("dpi")
    print("DPI info:", dpi)
    return dpi

get_image_dpi("floor_plan_4.png")
