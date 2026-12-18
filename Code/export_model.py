import numpy as np

def export_model(model, train_mean, train_std):
    with open("model_data.h", "w") as file:
        file.write("#pragma once\n\n")

        def write_array(name, values):
            values = np.asarray(values).flatten()
            contents = ", ".join(f"{float(v):.9e}f" for v in values)
            
            file.write(f"const float {name}[{len(values)}]" f"= {{{contents}}};\n\n")

        # Export preprocessing parameters
        write_array("PT_MEAN", train_mean)
        write_array("PT_STD", train_std)

        # Export neural network parameters
        for i, layer in enumerate(model.layers, start=1):
            weights, biases = layer.get_weights()
            write_array(f"W{i}", weights)
            write_array(f"B{i}", biases)

    print("Model exported to model_data.h")
