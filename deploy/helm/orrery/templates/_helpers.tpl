{{- define "orrery.fullname" -}}{{ printf "%s-orrery" .Release.Name | trunc 63 | trimSuffix "-" }}{{- end -}}
{{- define "orrery.image" -}}{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}{{- end -}}
{{- define "orrery.labels" -}}
app.kubernetes.io/part-of: orrery
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
{{- define "orrery.env" -}}
- name: ORRERY_DATABASE_URL
  valueFrom: { secretKeyRef: { name: {{ .Values.database.existingSecret | default (include "orrery.fullname" .) }}, key: DATABASE_URL } }
- name: ORRERY_SECRET_KEY
  valueFrom: { secretKeyRef: { name: {{ include "orrery.fullname" . }}, key: SECRET_KEY } }
- name: ORRERY_ARTIFACT_STORE
  value: {{ .Values.artifacts.store | quote }}
{{- with .Values.artifacts.s3EndpointUrl }}
- name: ORRERY_S3_ENDPOINT_URL
  value: {{ . | quote }}
{{- end }}
- name: ORRERY_PUBLIC_URL
  value: {{ .Values.publicUrl | quote }}
- name: ORRERY_EMBEDDED_AGENT
  value: "false"
{{- end -}}
{{- define "orrery.envFrom" -}}
{{- with .Values.artifacts.existingSecret }}
envFrom:
  - secretRef: { name: {{ . }} }
{{- end }}
{{- end -}}
