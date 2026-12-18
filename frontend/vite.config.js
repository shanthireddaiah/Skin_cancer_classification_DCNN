import {defineConfig} from 'vite';
export default defineConfig({
 server:{port:5173,proxy:{'/api':{target:'http://127.0.0.1:8000',changeOrigin:false},'/health':{target:'http://127.0.0.1:8000'},'/docs':{target:'http://127.0.0.1:8000'},'/openapi.json':{target:'http://127.0.0.1:8000'}}}
});
