{{- define "agentship.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "agentship.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "agentship.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{ include "agentship.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "agentship.selectorLabels" -}}
app.kubernetes.io/name: {{ include "agentship.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "agentship.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "agentship.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{- define "agentship.image" -}}
{{- $tag := .Values.image.tag | default (printf "v%s" .Chart.AppVersion) -}}
{{- printf "%s:%s" .Values.image.repository $tag -}}
{{- end -}}

{{- define "agentship.databaseSecretName" -}}
{{- if .Values.cnpg.enabled -}}
{{- printf "%s-pg-app" (include "agentship.fullname" .) -}}
{{- else if .Values.database.existingSecret -}}
{{- .Values.database.existingSecret -}}
{{- else if .Values.database.url -}}
{{- include "agentship.fullname" . -}}
{{- end -}}
{{- end -}}

{{- define "agentship.databaseSecretKey" -}}
{{- if .Values.cnpg.enabled -}}
uri
{{- else -}}
{{- .Values.database.existingSecretKey -}}
{{- end -}}
{{- end -}}

{{- define "agentship.commonEnv" -}}
- name: PORT
  value: {{ .Values.service.port | quote }}
- name: AGENTSHIP_AGENTS_DIR
  value: {{ .Values.agents.dir | quote }}
- name: AGENTSHIP_AUTH_PROVIDER
  value: {{ .Values.auth.provider | quote }}
- name: AGENTSHIP_DATA_DIR
  value: /data
{{- if .Values.agents.allowInMemoryDurability }}
- name: AGENTSHIP_ALLOW_IN_MEMORY_DURABILITY
  value: "1"
{{- end }}
{{- if .Values.auth.trustForwardedFrom }}
- name: AGENTSHIP_TRUST_FORWARDED_FROM
  value: {{ .Values.auth.trustForwardedFrom | quote }}
{{- end }}
{{- if or .Values.auth.existingSecret .Values.auth.apiKeys }}
- name: AGENTSHIP_API_KEYS
  valueFrom:
    secretKeyRef:
      name: {{ .Values.auth.existingSecret | default (include "agentship.fullname" .) }}
      key: {{ .Values.auth.existingSecretKey }}
{{- end }}
{{- $dbSecret := include "agentship.databaseSecretName" . }}
{{- if $dbSecret }}
- name: AGENT_SESSION_STORE_URI
  valueFrom:
    secretKeyRef:
      name: {{ $dbSecret }}
      key: {{ include "agentship.databaseSecretKey" . }}
{{- end }}
{{- if or .Values.otelCollector.enabled .Values.otelCollector.endpoint }}
- name: AGENTSHIP_OTEL_EXPORTERS
  value: "otlp"
- name: OTEL_EXPORTER_OTLP_ENDPOINT
  value: {{ .Values.otelCollector.endpoint | default (printf "http://%s-otel-collector:4318" (include "agentship.fullname" .)) | quote }}
{{- end }}
{{- with .Values.env }}
{{ toYaml . }}
{{- end }}
{{- end -}}
