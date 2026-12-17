#!/usr/bin/env bash
# Installs the cluster add-ons the later stages need, each pinned to a version:
#   - NVIDIA device plugin : advertises nvidia.com/gpu on GPU nodes so pods can request a GPU
#   - KEDA                 : scales trial Jobs from the SQS queue depth (Stage 2)
#   - kube-prometheus-stack: Prometheus + Grafana for reward dashboards (Stages 2 and 3)
# Karpenter and gVisor are installed separately (karpenter/ and gvisor/ folders).
set -euo pipefail

helm repo add nvdp https://nvidia.github.io/k8s-device-plugin >/dev/null
helm repo add kedacore https://kedacore.github.io/charts >/dev/null
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo update >/dev/null

# NVIDIA device plugin: runs only on GPU nodes (it tolerates their taint).
helm upgrade --install nvdp nvdp/nvidia-device-plugin --version 0.20.2 \
  --namespace nvidia-device-plugin --create-namespace \
  --set-json 'nodeSelector={"pool":"gpu"}' \
  --set-json 'tolerations=[{"key":"nvidia.com/gpu","operator":"Exists","effect":"NoSchedule"}]'

# KEDA: the operator, the metrics server and the admission webhook.
helm upgrade --install keda kedacore/keda --version 2.21.2 \
  --namespace keda --create-namespace \
  --set-json 'nodeSelector={"pool":"sandbox"}' --wait

# Prometheus + Grafana. Small settings for a lab; every PodMonitor in any
# namespace is picked up (podMonitorSelectorNilUsesHelmValues=false).
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace -f "$(dirname "$0")/monitoring-values.yaml" --wait --timeout 10m

kubectl get pods -n nvidia-device-plugin -n keda 2>/dev/null || true
kubectl get pods -n keda
kubectl get pods -n monitoring
