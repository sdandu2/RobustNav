import { defineConfig } from 'vite';
export default defineConfig({base:'/static/neon/',build:{outDir:'../web/neon',emptyOutDir:true},server:{proxy:{'/api':'http://127.0.0.1:8000','/research-files':'http://127.0.0.1:8000'}}});
