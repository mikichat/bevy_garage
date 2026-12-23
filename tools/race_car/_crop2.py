from PIL import Image
im = Image.open(r'C:/Users/cmy/.deskcrew/shots/your-agent-w1.png')
box = (520, 400, 770, 680)
c = im.crop(box)
c = c.resize((c.width*4, c.height*4), Image.LANCZOS)
c.save('target/open_world_crop.png')
