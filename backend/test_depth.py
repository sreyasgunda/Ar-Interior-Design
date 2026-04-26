from utils.depth_generator import generate_depth

input_image = "../uploads/test.jpg"
output_image = "outputs/depth.jpg"

generate_depth(input_image, output_image)

print("Depth map generated successfully")
