from spikingjelly.activation_based import neuron, layer, surrogate, base, functional
import spikingjelly
from torch import nn

# tau: membrane time constant
# Small tau = fast decay, large tau = slow decay

# bias=False because BatchNorm provides a learnable offset

# ATan: surrogate gradient for backpropagation through spikes, because binary classification; derivative is mostly null; Gute Auswahl muss untersucht werden
# Bei binären Spikes verhält sich das MaxPooling wie eine logische ODER-Verknüpfung innerhalb des betrachteten Bereichs
# Zunehmende Netzwerktiefe: sollen komplexere Merkmale aus der vorherigen Feature-Map kombiniert werdne
# ZB: Geflochtene Seilstrukturen, Faserorientierungen, Sielkionturen, Lokale UNregelmäßigkeiten

# Tiefer: Kann Aufransungen, Unterbrohcene Flechtmuster und Abstehende Fasern und lokale Materialverformungen erkennen

class GlAIder(nn.Module):
    def __init__(self):
        super().__init__() # Initialisiert die Übergeordnete Klasse nn.Module 
        self.net = nn.Sequential(
            # in_channels = 2, wegen on- and off-Events getrennt verarbeiten
            layer.Conv2d(in_channels=2, out_channels=16, kernel_size=(3,3), padding = 1, stride=1, bias=False),
            layer.BatchNorm2d(num_features=16),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan(), detach_reset=True), #tau: leakage rate, 2 fast leak, 20 slow
            layer.MaxPool2d((2, 2)),
            layer.Conv2d(in_channels=16, out_channels=32, kernel_size=(3,3), padding = 1, stride=1, bias=False), # No bias, because batchNorm2d has a learnable offset
            layer.BatchNorm2d(num_features=32),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan(), detach_reset=True), # ATan always the safe choice
            layer.MaxPool2d((2, 2)), # Um den Faktor 4 reduziert
            layer.Conv2d(in_channels=32, out_channels=64, kernel_size=(3,3), padding = 1, stride=1, bias=False),
            layer.BatchNorm2d(num_features=64),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan(), detach_reset=True),
            layer.MaxPool2d((2, 2)), #kernelsize=(2, 2), stride (2, 2), automatisch
            
            # Dieser Block soll Merkmale bombinieren, anhand derer sich beispielsweise ein intakter Spleiß von einer tatsächlichen Beschädigung unterscheidne lässt
            layer.Conv2d(in_channels=64, out_channels=128, kernel_size=(3,3), padding = 1, stride=1, bias=False),
            layer.BatchNorm2d(num_features=128),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan(), detach_reset=True),
            
            # 2 gewünschte Ausgangshöhe, 4 gewünschte Ausgangsbreite; Es werden die Mittelwerte der räumlchen Bereiche betrachtet
            layer.AdaptiveAvgPool2d((2, 4)), # Jede Feature Map reduziert auf eine festgelegte räumliche Größe 
            layer.Flatten(),
            # 128 x 2 x 4 -> 1024


            # In Features, out features; 0: intakt 1: beschädigt
            # Warum Kein lif? Möchten kontinuerliche KLassenwerte erhalten und wir können die Cross-Entropy-Loss Funktion verwenden
            layer.Linear(1024, 2) #  Lineare Schicht -> Fully Connected Layer, kombiniert zuvor extrahierte Merkmale zu den beiden Klassenwerten
        )
        functional.set_step_mode(self, step_mode='m') # Berücksichtigung der zeitlichen Reihenfolge der Signale
        #Wichtig ist, dass step_mode='m' weder die Anzahl der Zeitschritte festlegt noch automatisch die Neuronenzustände zwischen unabhängigen Batches zurücksetzt. Die Anzahl der Zeitschritte ergibt sich aus deinem Eingangstensor.



    # Beschreibe den datenfluss; Eingabe x durch alle layer; mean(0) = Mittelwert über alle Zeitschritte
    def forward(self, x):
        return self.net(x).mean(0) # Gibt das Ergebnis der Eingabe zurück

if __name__ == "__main__":
    import torch
    from dataset import get_loader

    model = GlAIder().eval()
    frames, labels = next(iter(get_loader("train", batch_size=2)))
    with torch.no_grad():
        output = model(frames)
    functional.reset_net(model)
    print("Eingabe:", frames.shape, "Labels:", labels, "Ausgabe:", output.shape)