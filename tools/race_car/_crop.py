from PIL import Image
im = Image.open('chase_cam_shot.png')
print(im.size)
box = (520, 260, 780, 500)
c = im.crop(box)
c = c.resize((c.width*4, c.height*4), Image.LANCZOS)
c.save('target/chase_crop.png')
