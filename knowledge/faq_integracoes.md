# FAQ — Integrações e APIs

## Como funciona a integração com o CRM?
A integração usa webhooks: cada mudança de etapa de negócio ou criação de ticket dispara um evento assinado (HMAC) para a URL configurada pelo cliente. Eventos são reenviados com backoff exponencial por até 24 horas em caso de falha.

## Autenticação da API
A API REST usa tokens Bearer com rotação recomendada a cada 90 dias. Chaves nunca devem ser enviadas por e-mail ou chat; use o cofre de segredos. Requisições são limitadas a 600 por minuto por token.

## Exportação de dados
Exportações completas (contas, negócios, tickets) estão disponíveis em CSV e JSON pelo portal, com dados pessoais mascarados por padrão conforme a LGPD. A exportação sem mascaramento exige perfil de administrador e fica registrada em auditoria.
