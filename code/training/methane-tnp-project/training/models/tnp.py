class TransformerNeuralProcess(nn.Module):
    def __init__(self, encoder, decoder):
        super(TransformerNeuralProcess, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, xc, yc, xt, time_grid=None):
        # Encode the input data
        encoded = self.encoder(xc, yc, xt, time_grid)
        # Decode the encoded representation to get the output
        output = self.decoder(encoded)
        return output

    def training_step(self, batch):
        xc, yc, xt = batch['xc'], batch['yc'], batch['xt']
        output = self.forward(xc, yc, xt)
        loss = self.compute_loss(output, batch['target'])
        return loss

    def compute_loss(self, output, target):
        # Define the loss function (e.g., MSE)
        return nn.MSELoss()(output, target)