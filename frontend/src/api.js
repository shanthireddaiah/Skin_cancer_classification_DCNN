export async function api(path, options = {}) {
  const {body, method = 'GET', ...rest} = options;
  const headers = { 'X-DermaVision-Client':'web', ...(rest.headers || {}) };
  let requestBody = body;
  if (body && !(body instanceof FormData)) {
    headers['Content-Type']='application/json';
    requestBody=JSON.stringify(body);
  }
  const response=await fetch('/api/v1'+path,{...rest,method,headers,body:requestBody,credentials:'same-origin'});
  const data=await response.json().catch(()=>({detail:'Server response was not JSON.'}));
  if(!response.ok){
    const message=Array.isArray(data.detail)?data.detail.map(e=>e.msg).join('; '):data.detail||'Request failed.';
    const error=new Error(message);error.status=response.status;throw error;
  }
  return data;
}
