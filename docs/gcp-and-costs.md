# GCP und Kosten

Akt I läuft komplett auf dem Laptop und gegen APIs. GCP kommt ab Akt II (Training) und in Kapitel 18 (GKE). Diese Seite ist die Checkliste, bevor die erste GPU läuft.

## API-Kosten in Akt I

| Aktion | Kosten |
|---|---|
| Alle Lektionen und Tests im Sample-Modus | 0 USD |
| `make record` für Kapitel 01 | unter 0,05 USD |
| Ein Kapitel live mit kleinen Modellen durchspielen | unter 1 USD |

Preise stehen mit Stand und Quellen in `src/lab/core/cost.py`.

## Vor der ersten GPU

1. **Projekt und Budget:** eigenes Projekt, Budget-Alarm bei 50, 90 und 100 Prozent (Billing → Budgets & alerts).
2. **Quota:** GPU-Quota für L4 in `europe-west4` beantragen; für Multi-GPU zusätzlich A100 oder H100.
3. **Spot:** Trainingsläufe auf Spot-VMs, mit Checkpoints alle 10 Minuten (Kapitel 15 zeigt, warum).
4. **Kill-Switch:** Budget-Alarm über Pub/Sub an eine Cloud Function, die alle GPU-VMs des Projekts stoppt.
5. **Aufräumen:** Jede Build-Session mit GCP endet mit `make platform-down` und einem Blick auf die Abrechnung.

Konkrete Befehle und Terraform kommen mit Kapitel 10 und 18.
